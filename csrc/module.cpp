// pybind11 entry point for the BigRabbit for Mac Metal engine.
//
// Every call that can block for a meaningful time (model load, decode) releases the GIL.
// That is load-bearing for the single-process control-plane design: uvicorn's event loop
// and the decode loop share this process, so a decode that held the GIL would stall
// /health and every concurrent request.

#include <memory>
#include <string>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "batch.h"
#include "context.h"
#include "model.h"

namespace py = pybind11;

PYBIND11_MODULE(_br_metal, m) {
    // pybind11's default translators already map std::invalid_argument and
    // std::length_error (Batch's overflow guard) onto Python ValueError, so every
    // bounds check added in Phase 1 reaches Python as an exception, not an abort().
    m.doc() = "BigRabbit for Mac: llama.cpp/Metal bindings (Phase 1)";

    m.def("backend_init", &br::backend_init_once,
          "Initialize the ggml/llama backend (idempotent; called on module import).");

    py::enum_<llama_load_mode>(m, "LoadMode")
        .value("AUTO",       LLAMA_LOAD_MODE_AUTO)
        .value("NONE",       LLAMA_LOAD_MODE_NONE)
        .value("MMAP",       LLAMA_LOAD_MODE_MMAP)
        .value("MLOCK",      LLAMA_LOAD_MODE_MLOCK)
        .value("MMAP_MLOCK", LLAMA_LOAD_MODE_MMAP_MLOCK)
        .value("DIRECT_IO",  LLAMA_LOAD_MODE_DIRECT_IO);

    py::enum_<llama_lazy_mode>(m, "LazyMode")
        .value("OFF",  LLAMA_LAZY_MODE_OFF)
        .value("AUTO", LLAMA_LAZY_MODE_AUTO)
        .value("ON",   LLAMA_LAZY_MODE_ON);

    py::class_<br::ModelParams>(m, "ModelParams")
        .def(py::init<>())
        .def_readwrite("n_gpu_layers", &br::ModelParams::n_gpu_layers)
        .def_readwrite("load_mode",    &br::ModelParams::load_mode)
        .def_readwrite("lazy_mode",    &br::ModelParams::lazy_mode)
        .def_readwrite("no_alloc",     &br::ModelParams::no_alloc)
        // MoE expert residency: "metal" (default) or "cpu" (SPEC-expert-placement.md).
        .def_readwrite("expert_weights", &br::ModelParams::expert_weights);

    py::class_<br::ContextParams>(m, "ContextParams")
        .def(py::init<>())
        .def_readwrite("n_ctx",           &br::ContextParams::n_ctx)
        .def_readwrite("n_batch",         &br::ContextParams::n_batch)
        .def_readwrite("n_ubatch",        &br::ContextParams::n_ubatch)
        .def_readwrite("n_seq_max",       &br::ContextParams::n_seq_max)
        .def_readwrite("n_threads",       &br::ContextParams::n_threads)
        .def_readwrite("n_threads_batch", &br::ContextParams::n_threads_batch)
        .def_readwrite("flash_attn",      &br::ContextParams::flash_attn)
        // Unified KV buffer: required for a partial-range memory_seq_cp (prefix fork).
        .def_readwrite("kv_unified",      &br::ContextParams::kv_unified)
        // Recurrent-state rollback snapshots for partial memory_seq_rm on hybrids.
        .def_readwrite("n_rs_seq",        &br::ContextParams::n_rs_seq)
        // MoE router distribution recording (one graph split per MoE layer
        // per decode while on -- profile, don't serve, with it).
        .def_readwrite("record_experts",  &br::ContextParams::record_experts)
        // KV cache tensor type by ggml name: f16 (default), q8_0, q4_0.
        .def_readwrite("kv_type",         &br::ContextParams::kv_type);

    py::class_<br::ExpertFrame>(m, "ExpertFrame")
        .def_readonly("layer", &br::ExpertFrame::layer)
        .def_readonly("n_tokens", &br::ExpertFrame::n_tokens)
        .def_readonly("probs", &br::ExpertFrame::probs);

    py::class_<br::SamplerParams>(m, "SamplerParams")
        .def(py::init<>())
        .def_readwrite("temp",  &br::SamplerParams::temp)
        .def_readwrite("top_k", &br::SamplerParams::top_k)
        .def_readwrite("top_p", &br::SamplerParams::top_p)
        .def_readwrite("seed",  &br::SamplerParams::seed);

    py::class_<br::Model, std::shared_ptr<br::Model>>(m, "Model")
        .def(py::init<const std::string &, const br::ModelParams &>(),
             py::arg("path"), py::arg("params") = br::ModelParams(),
             py::call_guard<py::gil_scoped_release>())
        .def("tokenize", &br::Model::tokenize,
             py::arg("text"), py::arg("add_special") = true, py::arg("parse_special") = true)
        .def("token_to_piece", &br::Model::token_to_piece,
             py::arg("token"), py::arg("special") = false)
        .def("token_to_piece_bytes",
             [](const br::Model & self, llama_token token, bool special) {
                 return py::bytes(self.token_to_piece_raw(token, special));
             },
             py::arg("token"), py::arg("special") = false,
             "The piece's raw bytes, before any UTF-8 repair: a character spelled "
             "over several byte-fallback tokens can only be joined from these.")
        .def("detokenize", &br::Model::detokenize,
             py::arg("tokens"), py::arg("unparse_special") = false)
        .def("is_eog", &br::Model::is_eog, py::arg("token"))
        .def("meta_val", &br::Model::meta_val, py::arg("key"))
        .def("apply_chat_template", &br::Model::apply_chat_template,
             py::arg("messages"), py::arg("add_assistant") = true,
             "Render [(role, content), ...] into a prompt via the model's own template.")
        .def_property_readonly("chat_template", &br::Model::chat_template)
        .def_property_readonly("path",        &br::Model::path)
        .def_property_readonly("n_ctx_train", &br::Model::n_ctx_train)
        .def_property_readonly("n_embd",      &br::Model::n_embd)
        .def_property_readonly("n_layer",     &br::Model::n_layer)
        .def_property_readonly("n_vocab",     &br::Model::n_vocab)
        .def_property_readonly("size_bytes",  &br::Model::size_bytes)
        .def_property_readonly("n_params",    &br::Model::n_params)
        .def_property_readonly("desc",        &br::Model::desc)
        .def("close", &br::Model::close,
             "Free the weights now. Close every Context on this model FIRST; required "
             "for deterministic shutdown (see Model::close in model.h).")
        .def_property_readonly("closed", &br::Model::closed)
        .def("__repr__", [](const br::Model & self) {
            return self.closed() ? std::string("<bigrabbit.Model closed>")
                                 : "<bigrabbit.Model '" + self.desc() + "'>";
        });

    py::class_<br::Batch>(m, "Batch")
        .def(py::init<int32_t, int32_t>(),
             py::arg("capacity"), py::arg("n_seq_max_per_token") = 1)
        .def("clear", &br::Batch::clear)
        .def("add", &br::Batch::add,
             py::arg("token"), py::arg("pos"), py::arg("seq_id"), py::arg("logits") = false,
             "Append a token; returns its batch row index (raises past capacity).")
        .def("add_shared", &br::Batch::add_shared,
             py::arg("token"), py::arg("pos"), py::arg("seq_ids"), py::arg("logits") = false)
        .def_property_readonly("n_tokens", &br::Batch::n_tokens)
        .def_property_readonly("capacity", &br::Batch::capacity)
        .def_property_readonly("n_seq_max_per_token", &br::Batch::n_seq_max_per_token)
        .def_property_readonly("max_seq_id", &br::Batch::max_seq_id)
        .def_property_readonly("max_pos", &br::Batch::max_pos)
        .def("__len__", &br::Batch::n_tokens)
        .def("__repr__", [](const br::Batch & self) {
            return "<bigrabbit.Batch " + std::to_string(self.n_tokens()) + "/" +
                   std::to_string(self.capacity()) + " tokens>";
        });

    py::class_<br::Context>(m, "Context")
        .def(py::init<std::shared_ptr<br::Model>, const br::ContextParams &, const br::SamplerParams &>(),
             py::arg("model"),
             py::arg("params")  = br::ContextParams(),
             py::arg("sampler") = br::SamplerParams(),
             py::call_guard<py::gil_scoped_release>())
        .def("decode_seq0", &br::Context::decode_seq0, py::arg("tokens"),
             py::call_guard<py::gil_scoped_release>())
        .def("sample_last", &br::Context::sample_last,
             py::call_guard<py::gil_scoped_release>())
        .def("accept", &br::Context::accept, py::arg("token"))
        // Batched step. The caller's reference keeps `batch` alive for the whole call,
        // so releasing the GIL cannot let Python free the arrays llama_decode reads.
        .def("decode", &br::Context::decode, py::arg("batch"),
             py::call_guard<py::gil_scoped_release>())
        .def("set_seq_sampler", &br::Context::set_seq_sampler,
             py::arg("seq_id"), py::arg("sampler") = br::SamplerParams())
        .def("reset_seq_sampler", &br::Context::reset_seq_sampler, py::arg("seq_id"))
        .def("has_seq_sampler", &br::Context::has_seq_sampler, py::arg("seq_id"))
        .def("sample_seq", &br::Context::sample_seq, py::arg("seq_id"), py::arg("idx"),
             py::call_guard<py::gil_scoped_release>())
        .def("accept_seq", &br::Context::accept_seq, py::arg("seq_id"), py::arg("token"))
        .def("row_has_logits", &br::Context::row_has_logits, py::arg("idx"))
        // sample_last()'s precondition, exposed so a caller can ask instead of catching.
        .def_property_readonly("any_row_has_logits", &br::Context::any_row_has_logits)
        .def("memory_seq_rm", &br::Context::memory_seq_rm,
             py::arg("seq_id"), py::arg("p0") = -1, py::arg("p1") = -1,
             "Drop a KV range; returns llama.cpp's verdict. A partial rm can "
             "report False (hybrid without rollback snapshots) -- callers that "
             "packed past the rewind point must check.")
        .def("memory_seq_cp", &br::Context::memory_seq_cp,
             py::arg("src"), py::arg("dst"), py::arg("p0") = -1, py::arg("p1") = -1)
        .def("memory_seq_keep", &br::Context::memory_seq_keep, py::arg("seq_id"))
        .def("state_seq_get_size", &br::Context::state_seq_get_size, py::arg("seq_id"),
             py::call_guard<py::gil_scoped_release>(),
             "T12c: byte size of serialized state for seq_id (llama_state_seq_get_size).")
        .def("state_seq_get_data",
             [](br::Context & self, llama_seq_id seq_id) {
                 auto v = self.state_seq_get_data(seq_id);
                 return py::bytes(reinterpret_cast<const char *>(v.data()), v.size());
             },
             py::arg("seq_id"), py::call_guard<py::gil_scoped_release>(),
             "T12c: serialized KV+state for seq_id as bytes (llama_state_seq_get_data).")
        .def("state_seq_set_data",
             [](br::Context & self, llama_seq_id seq_id, py::bytes data) {
                 std::string s = data;
                 std::vector<uint8_t> v(s.begin(), s.end());
                 return self.state_seq_set_data(seq_id, v);
             },
             py::arg("seq_id"), py::arg("data"), py::call_guard<py::gil_scoped_release>(),
             "T12c: restore serialized state into seq_id, returns bytes consumed (llama_state_seq_set_data).")
        .def("expert_activations", &br::Context::expert_activations,
             "Drain this decode's recorded MoE router frames (consume "
             "semantics: reading clears). Empty unless built with record_experts.")
        .def("probe_metal_write", &br::Context::probe_metal_write,
             "Spike gate for SSD fetch: Metal shared buffers are CPU-writable on UMA.")
        .def("fetch_expert", &br::Context::fetch_expert,
             py::arg("layer"), py::arg("expert_idx"),
             "Simulate SSD fetch of expert slab (0.35ms, T11c spike).")
        .def_property_readonly("decode_calls", &br::Context::decode_calls)
        .def_property_readonly("n_ctx",     &br::Context::n_ctx)
        .def_property_readonly("n_batch",   &br::Context::n_batch)
        .def_property_readonly("n_ubatch",  &br::Context::n_ubatch)
        .def_property_readonly("n_seq_max", &br::Context::n_seq_max)
        .def_property_readonly("n_ctx_seq", &br::Context::n_ctx_seq)
        .def_property_readonly("n_rs_seq", &br::Context::n_rs_seq)
        .def_property_readonly("kv_unified", &br::Context::kv_unified)
        .def("close", &br::Context::close,
             "Release the llama_context and its samplers now. Idempotent; required for "
             "deterministic server shutdown (see Context::close in context.h).")
        .def_property_readonly("closed", &br::Context::closed);
}
