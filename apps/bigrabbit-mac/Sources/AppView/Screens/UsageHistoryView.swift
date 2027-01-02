import SwiftUI

/// Per-model request and token totals from `/admin/api/usage`.
///
/// The server keeps counters, not a time series: the figures count from when
/// it started, so there is no range to pick and no per-day chart to draw.
/// On-screen-only polling, independent of the live serving stats.
struct UsageHistoryView: View {
    @Environment(\.brTheme) private var theme
    @Environment(AppServices.self) private var services
    @State private var model = ""
    @State private var data: UsageHistoryDTO?
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SectionHeader(String(localized: "status.usage.heading.totals",
                                 defaultValue: "Usage",
                                 comment: "Section header for the per-model usage totals panel"),
                          subtitle: String(localized: "status.usage.subtitle.since_start",
                                           defaultValue: "Requests and tokens since the server started",
                                           comment: "Subtitle under the usage header saying the figures count from server start"))
            HStack {
                Picker(String(localized: "status.usage.model",
                              defaultValue: "Model",
                              comment: "Picker label for the usage history model filter"),
                       selection: $model) {
                    Text(String(localized: "status.usage.all_models",
                                defaultValue: "All Models",
                                comment: "Usage history model filter option that includes every model")).tag("")
                    ForEach(modelIds, id: \.self) { Text($0).tag($0) }
                }
            }
            .padding(.horizontal, 18)
            if let error {
                Text(error).font(.brText(12)).foregroundStyle(.secondary)
                    .padding(.horizontal, 18)
            }
            if let data {
                let shown = Self.totals(in: data, for: model)
                totals(shown)
                if shown.requests == 0 {
                    Text(String(localized: "status.usage.empty.since_start",
                                defaultValue: "No requests served since the server started.",
                                comment: "Shown when no requests have been recorded since the server started"))
                        .font(.brText(12)).foregroundStyle(.secondary)
                        .padding(.horizontal, 18)
                }
                let rows = Self.rows(in: data, for: model)
                if !rows.isEmpty {
                    ListGroup {
                        ForEach(Array(rows.enumerated()), id: \.offset) { index, row in
                            Row(label: row.modelId ?? "", sublabel: detail(row),
                                isLast: index == rows.count - 1) {
                                VStack(alignment: .trailing, spacing: 3) {
                                    Text(String(localized: "status.usage.row.tokens",
                                                defaultValue: "\(compact(row.totalTokens)) tokens",
                                                comment: "Per-model total token count; placeholder is a compact number"))
                                    Text(String(localized: "status.usage.row.requests_speed",
                                                defaultValue: "\(row.requests) requests · \(speed(row.generationTps)) tok/s",
                                                comment: "Per-model request count and output speed; placeholders are a count and a formatted tokens-per-second value"))
                                        .foregroundStyle(.secondary)
                                }.font(.brMono(11))
                            }
                        }
                    }
                }
            } else if error == nil {
                ProgressView().padding(.horizontal, 18)
            }
        }
        .task {
            while !Task.isCancelled {
                do {
                    let result = try await services.client.getUsage()
                    try Task.checkCancellation()
                    data = result
                    error = nil
                    // A model that is no longer reported (stats were
                    // cleared) cannot stay selected: the picker would show
                    // a blank and the tiles a model with no figures.
                    if !model.isEmpty && !result.models.contains(where: { $0.modelId == model }) {
                        model = ""
                    }
                } catch {
                    if Task.isCancelled { return }
                    data = nil
                    self.error = String(localized: "status.usage.unavailable",
                                        defaultValue: "Usage history is unavailable. Inference continues normally.",
                                        comment: "Error shown when the usage history endpoint cannot be reached")
                }
                do { try await Task.sleep(for: .seconds(15)) } catch { return }
            }
        }
    }

    private var modelIds: [String] {
        data?.models.compactMap(\.modelId) ?? []
    }

    /// The figures for the tiles: the server's totals for every model, or
    /// the selected model's own row. The server's `totals` always covers all
    /// models, so a per-model view has to come from that model's row.
    nonisolated static func totals(in data: UsageHistoryDTO, for model: String) -> UsageHistoryDTO.UsageTotalsDTO {
        guard !model.isEmpty else { return data.totals }
        return data.models.first { $0.modelId == model } ?? data.totals
    }

    nonisolated static func rows(in data: UsageHistoryDTO, for model: String) -> [UsageHistoryDTO.UsageTotalsDTO] {
        model.isEmpty ? data.models : data.models.filter { $0.modelId == model }
    }

    private func totals(_ value: UsageHistoryDTO.UsageTotalsDTO) -> some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 130))], spacing: 10) {
            tile(String(localized: "status.usage.tile.requests",
                        defaultValue: "Requests",
                        comment: "Usage history tile label for request count"),
                 value.requests)
            tile(String(localized: "status.usage.tile.total",
                        defaultValue: "Total Tokens",
                        comment: "Usage history tile label for prompt plus output tokens"),
                 value.totalTokens)
            tile(String(localized: "status.usage.tile.prompt",
                        defaultValue: "Prompt Tokens",
                        comment: "Usage history tile label for prompt tokens"),
                 value.promptTokens)
            tile(String(localized: "status.usage.tile.output",
                        defaultValue: "Output Tokens",
                        comment: "Usage history tile label for generated tokens"),
                 value.completionTokens)
            tile(String(localized: "status.usage.tile.cached",
                        defaultValue: "Cached Tokens",
                        comment: "Usage history tile label for prompt tokens served from cache"),
                 value.cachedTokens)
        }.padding(.horizontal, 18)
    }

    private func tile(_ label: String, _ value: Int) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label).font(.brText(11)).foregroundStyle(theme.textSecondary)
            Text(compact(value)).font(.brDisplay(20, weight: .bold)).foregroundStyle(theme.text)
        }
        .frame(maxWidth: .infinity, alignment: .leading).padding(12)
        .background(theme.groupBg, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.groupBorder, lineWidth: 1))
        .help(value.formatted())
    }

    private func compact(_ count: Int) -> String {
        count.formatted(.number.notation(.compactName).precision(.fractionLength(0...1)))
    }

    private func speed(_ value: Double?) -> String {
        value.map { String(format: "%.1f", $0) } ?? "—"
    }

    private func detail(_ row: UsageHistoryDTO.UsageTotalsDTO) -> String {
        String(localized: "status.usage.row.detail",
               defaultValue: "Prompt \(compact(row.promptTokens)) · output \(compact(row.completionTokens)) · cached \(compact(row.cachedTokens))",
               comment: "Per-model breakdown sublabel; placeholders are compact prompt, output, and cached token counts")
    }
}
