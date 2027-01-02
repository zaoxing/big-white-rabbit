// Renders every screen of the main window to a PNG, in light and dark.
//
// Not an assertion about pixels: a way to LOOK at the app from a build that
// has no screen-recording permission (CI, a remote shell). Off unless
// BR_SNAPSHOT_DIR names a directory; BR_SNAPSHOT_PORT is the port of a
// running server to fill the screens with real data (default 1919). With
// xcodebuild, pass them as TEST_RUNNER_BR_SNAPSHOT_DIR=... .

import AppKit
import SwiftUI
import XCTest
@testable import BigRabbit

@MainActor
final class UISnapshotTests: XCTestCase {

    func testRenderEveryScreen() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["BR_SNAPSHOT_DIR"], !dir.isEmpty else {
            throw XCTSkip("BR_SNAPSHOT_DIR is not set")
        }
        let out = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let port = env["BR_SNAPSHOT_PORT"].flatMap(Int.init) ?? 1919
        let only = env["BR_SNAPSHOT_ONLY"].map { Set($0.split(separator: ",").map(String.init)) }

        for (name, appearance) in [("light", NSAppearance.Name.aqua), ("dark", .darkAqua)] {
            let config = AppConfig(bindAddress: "127.0.0.1", port: port, apiKey: nil,
                                   basePath: NSTemporaryDirectory(),
                                   modelDir: NSTemporaryDirectory(), hfEndpoint: "")
            let services = AppServices(config: config, server: nil)
            let host = NSHostingView(rootView: AppView().environment(services))
            let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 1040, height: 720),
                                  styleMask: [.titled, .fullSizeContentView], backing: .buffered, defer: false)
            window.appearance = NSAppearance(named: appearance)
            window.contentView = host
            window.orderFrontRegardless()

            for section in AppSection.allCases where only?.contains(section.rawValue) ?? true {
                services.requestedSection = section
                // Let the screen mount, fetch from the server and settle.
                RunLoop.main.run(until: Date().addingTimeInterval(section == .status ? 3.0 : 2.0))
                guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { continue }
                host.cacheDisplay(in: host.bounds, to: rep)
                guard let png = rep.representation(using: .png, properties: [:]) else { continue }
                try png.write(to: out.appendingPathComponent("\(name)-\(section.rawValue).png"))
            }
            window.orderOut(nil)

            // The first-run wizard: its two pages.
            guard only == nil || only!.contains("welcome") else { continue }
            let vm = WelcomeViewModel(services: services, server: nil)
            for page in ["intro", "setup"] {
                if page == "setup" { vm.beginSetup() }
                let view = NSHostingView(rootView: WelcomeView(vm: vm))
                let panel = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 680, height: 620),
                                     styleMask: [.titled, .fullSizeContentView], backing: .buffered, defer: false)
                panel.appearance = NSAppearance(named: appearance)
                panel.contentView = view
                panel.orderFrontRegardless()
                RunLoop.main.run(until: Date().addingTimeInterval(1.0))
                if let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
                    view.cacheDisplay(in: view.bounds, to: rep)
                    try rep.representation(using: .png, properties: [:])?
                        .write(to: out.appendingPathComponent("\(name)-welcome-\(page).png"))
                }
                panel.orderOut(nil)
            }
        }
    }
}
