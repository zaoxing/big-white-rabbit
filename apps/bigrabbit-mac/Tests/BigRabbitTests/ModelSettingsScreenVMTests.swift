// The model settings screen edits four sampling values and saves them as a
// per-model profile exposed as a model. These tests pin the parts that
// decide what reaches the server: which keys are written, that a new
// profile is exposed, and that loading a profile never loses or invents
// values.

import XCTest
import SwiftUI
@testable import BigRabbit

@MainActor
final class ModelSettingsScreenVMTests: XCTestCase {

    // MARK: - Settings assembly

    func testWorkingSettingsCarryOnlyFilledFields() throws {
        let vm = ModelSettingsScreenVM()
        vm.temperature = "0.6"
        vm.topK = "20"

        let settings = try vm.workingSettings().get()

        XCTAssertEqual(settings["temperature"]?.value as? Double, 0.6)
        XCTAssertEqual(settings["top_k"]?.value as? Int, 20)
        XCTAssertNil(settings["top_p"])
        XCTAssertNil(settings["max_tokens"])
        XCTAssertEqual(settings.count, 2)
    }

    func testWorkingSettingsKeepKeysTheEditorDoesNotOwn() throws {
        // An update replaces the whole settings dict on the server, so keys
        // set elsewhere (the web dashboard, a hand-edited file) have to be
        // sent back or they are lost.
        let vm = ModelSettingsScreenVM()
        vm.temperature = "1"
        let base: [String: AnyCodable] = [
            "seed": AnyCodable(7),
            "temperature": AnyCodable(0.2),
            "top_p": AnyCodable(0.9),
        ]

        let settings = try vm.workingSettings(over: base).get()

        XCTAssertEqual(settings["seed"]?.value as? Int, 7)
        XCTAssertEqual(settings["temperature"]?.value as? Double, 1)
        // The field is empty in the editor, so the saved value is cleared.
        XCTAssertNil(settings["top_p"])
    }

    func testWorkingSettingsRejectOutOfRangeValues() {
        let vm = ModelSettingsScreenVM()
        vm.topP = "1.5"
        XCTAssertThrowsError(try vm.workingSettings().get())

        vm.topP = ""
        vm.maxTokens = "0"
        XCTAssertThrowsError(try vm.workingSettings().get())
    }

    func testNewProfileIsExposedAsModel() throws {
        // An unexposed profile never reaches inference, so "Save as new"
        // has to ask for exposure itself.
        let vm = ModelSettingsScreenVM()
        let request = vm.createRequest(name: "fast", settings: ["temperature": AnyCodable(0.0)])

        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let object = try JSONSerialization.jsonObject(with: encoder.encode(request)) as? [String: Any]

        XCTAssertEqual(object?["name"] as? String, "fast")
        XCTAssertEqual(object?["expose_as_model"] as? Bool, true)
        XCTAssertEqual((object?["settings"] as? [String: Any])?["temperature"] as? Double, 0)
    }

    // MARK: - Editor state

    func testEditingAFieldMarksTheEditorUnsaved() {
        let vm = ModelSettingsScreenVM()
        XCTAssertEqual(vm.editorState, .empty)

        let binding = vm.bindProfile(Binding(
            get: { vm.temperature },
            set: { vm.temperature = $0 }
        ))
        binding.wrappedValue = "0.3"

        XCTAssertEqual(vm.temperature, "0.3")
        XCTAssertEqual(vm.editorState, .unsaved(basedOn: nil))
    }

    func testSettingTheSameValueDoesNotMarkUnsaved() {
        let vm = ModelSettingsScreenVM()
        vm.temperature = "0.3"
        let binding = vm.bindProfile(Binding(
            get: { vm.temperature },
            set: { vm.temperature = $0 }
        ))
        binding.wrappedValue = "0.3"

        XCTAssertFalse(vm.profileDirty)
    }

    func testSelectingAProfileLoadsItsValuesIntoTheEditor() {
        let vm = ModelSettingsScreenVM()
        vm.profiles = [
            makeProfile("coding", settings: [
                "temperature": AnyCodable(0.6),
                "top_p": AnyCodable(0.95),
                "top_k": AnyCodable(20),
                "max_tokens": AnyCodable(4096),
                "min_p": AnyCodable(0.1),
            ]),
        ]

        vm.selectProfile(name: "coding")

        XCTAssertEqual(vm.temperature, "0.6")
        XCTAssertEqual(vm.topP, "0.95")
        XCTAssertEqual(vm.topK, "20")
        XCTAssertEqual(vm.maxTokens, "4096")
        XCTAssertEqual(vm.editorState, .loaded(name: "coding"))
        XCTAssertEqual(vm.preview, ProfileRef(scope: .model, name: "coding"))
    }

    func testSelectingAProfileDoesNotOverwriteUnsavedEdits() {
        let vm = ModelSettingsScreenVM()
        vm.profiles = [makeProfile("coding", settings: ["temperature": AnyCodable(0.6)])]
        vm.temperature = "1.2"
        vm.profileDirty = true

        vm.selectProfile(name: "coding")

        XCTAssertEqual(vm.temperature, "1.2")
        XCTAssertEqual(vm.editorState, .unsaved(basedOn: nil))
        // The card still opens, so "Update with working" is reachable.
        XCTAssertEqual(vm.preview, ProfileRef(scope: .model, name: "coding"))
    }

    func testSelectingTheSameChipAgainClosesItsCard() {
        let vm = ModelSettingsScreenVM()
        vm.profiles = [makeProfile("coding", settings: [:])]

        vm.selectProfile(name: "coding")
        vm.selectProfile(name: "coding")

        XCTAssertNil(vm.preview)
        XCTAssertEqual(vm.editorState, .loaded(name: "coding"))
    }

    func testDiscardRestoresTheLoadedProfile() {
        let vm = ModelSettingsScreenVM()
        vm.profiles = [makeProfile("coding", settings: ["temperature": AnyCodable(0.6)])]
        vm.selectProfile(name: "coding")
        vm.temperature = "1.9"
        vm.topK = "5"
        vm.profileDirty = true

        vm.discardWorking()

        XCTAssertEqual(vm.temperature, "0.6")
        XCTAssertEqual(vm.topK, "")
        XCTAssertEqual(vm.editorState, .loaded(name: "coding"))
    }

    func testUsingAPresetCopiesOnlyTheAppliedValuesAsUnsavedWork() {
        let vm = ModelSettingsScreenVM()
        vm.profiles = [makeProfile("coding", settings: [:])]
        vm.selectProfile(name: "coding")
        let preset = PresetEntry(
            name: "qwen3-r-general",
            displayName: "qwen3 general",
            description: nil,
            settings: [
                "temperature": AnyCodable(1.0),
                "top_p": AnyCodable(0.95),
                "top_k": AnyCodable(20),
                "presence_penalty": AnyCodable(1.5),
                "enable_thinking": AnyCodable(true),
            ]
        )

        vm.usePreset(preset)

        XCTAssertEqual(vm.temperature, "1")
        XCTAssertEqual(vm.topP, "0.95")
        XCTAssertEqual(vm.topK, "20")
        XCTAssertEqual(vm.maxTokens, "")
        // Not tied to the profile that was loaded before: saving must not
        // overwrite it by accident.
        XCTAssertEqual(vm.editorState, .unsaved(basedOn: nil))
        XCTAssertEqual(vm.section, .basic)
        XCTAssertEqual(try? vm.workingSettings().get().keys.sorted(),
                       ["temperature", "top_k", "top_p"])
    }

    // MARK: - Exposed model id and names

    func testExposedModelIDPrefersTheServersValue() {
        let vm = ModelSettingsScreenVM()
        vm.modelID = "qwen-base"
        vm.profiles = [makeProfile("fast", settings: [:], modelId: "qwen-base:fast")]

        XCTAssertEqual(vm.exposedModelID(forProfile: "fast"), "qwen-base:fast")
        // Not listed yet: derived the same way the server derives it.
        XCTAssertEqual(vm.exposedModelID(forProfile: "new"), "qwen-base:new")
    }

    func testSuggestedNameIsUnique() {
        let vm = ModelSettingsScreenVM()
        XCTAssertEqual(vm.suggestSaveAsName(), "profile-1")

        vm.profiles = [makeProfile("profile-1", settings: [:]), makeProfile("profile-2", settings: [:])]
        XCTAssertEqual(vm.suggestSaveAsName(), "profile-3")

        vm.profiles = [makeProfile("coding", settings: [:])]
        vm.selectProfile(name: "coding")
        XCTAssertEqual(vm.suggestSaveAsName(), "coding-copy")
    }

    func testProfileNameRuleMatchesTheServer() {
        XCTAssertTrue(isValidProfileName("fast"))
        XCTAssertTrue(isValidProfileName("Qwen3.6_code-v2"))
        XCTAssertFalse(isValidProfileName(""))
        XCTAssertFalse(isValidProfileName("-leading-dash"))
        XCTAssertFalse(isValidProfileName("has space"))
        XCTAssertFalse(isValidProfileName("a:b"))
        XCTAssertFalse(isValidProfileName(String(repeating: "a", count: 65)))
    }

    func testSectionsAreProfilesAndBasic() {
        XCTAssertEqual(ModelSettingsScreenVM.Section.allCases, [.profiles, .basic])
    }

    private func makeProfile(
        _ name: String,
        settings: [String: AnyCodable],
        modelId: String? = nil
    ) -> ProfileDTO {
        ProfileDTO(
            name: name, displayName: name,
            description: nil, createdAt: nil, updatedAt: nil,
            sourceTemplate: nil, isBuiltin: false,
            exposeAsModel: true, modelId: modelId, hasEngineFields: false,
            settings: settings
        )
    }
}
