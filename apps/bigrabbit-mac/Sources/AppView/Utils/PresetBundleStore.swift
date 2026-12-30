// Source of the "Preset" chips on the per-model settings screen: the preset
// file that ships inside the app at
// Contents/Resources/bigrabbit/server/webui/static/br_preset.json, staged
// there by Scripts/build.sh with the rest of the bigrabbit package.
//
// A preset is a starting point only. Choosing one copies its sampling values
// into the editor; it reaches the server when saved as a profile.

import Foundation
import SwiftUI

@MainActor
@Observable
final class PresetBundleStore {
    private(set) var entries: [PresetEntry] = []

    init() {
        // Load synchronously so the first render of the chip strip already
        // has its entries.
        if let bundle = Self.loadFixture() {
            self.entries = bundle.presets
        }
    }

    /// The file is staged by `Scripts/build.sh`, not by Xcode, so look it up
    /// by path under `Bundle.main.resourceURL`; `Bundle.main.url(forResource:)`
    /// only finds Xcode-managed resources. A plain Xcode build has no such
    /// file and shows no presets.
    private static func loadFixture() -> PresetBundleDTO? {
        guard let resources = Bundle.main.resourceURL else { return nil }
        let url = resources
            .appendingPathComponent("bigrabbit", isDirectory: true)
            .appendingPathComponent("server", isDirectory: true)
            .appendingPathComponent("webui", isDirectory: true)
            .appendingPathComponent("static", isDirectory: true)
            .appendingPathComponent("br_preset.json")
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(PresetBundleDTO.self, from: data)
    }
}
