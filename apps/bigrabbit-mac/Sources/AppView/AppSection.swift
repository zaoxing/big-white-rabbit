// Top-level sections rendered by AppView's settings sidebar. Each case becomes
// one selectable row, with `title` driving the visible label (localized with a
// `defaultValue` fallback so the catalog isn't load-bearing) and `symbol`
// driving the SF Symbol on the row.
//
// Section groupings (Server / Models / Benchmark / General) live inline in
// AppView; the visual grouping is purely a layout decision in the shell.

import SwiftUI

enum AppSection: String, Hashable, CaseIterable, Identifiable, Sendable {
    case server, status, appearance, logs
    case models, downloads, integrations
    case throughputBench, contextBench
    case safety, about

    var id: String { rawValue }

    var title: String {
        switch self {
        case .server:
            return String(localized: "sidebar.server",
                          defaultValue: "Server",
                          comment: "Sidebar row label / navigation title for the Server section")
        case .status:
            return String(localized: "sidebar.status",
                          defaultValue: "Status",
                          comment: "Sidebar row label / navigation title for the Status section")
        case .appearance:
            return String(localized: "sidebar.appearance",
                          defaultValue: "Appearance",
                          comment: "Sidebar row label / navigation title for the Appearance section")
        case .logs:
            return String(localized: "sidebar.logs",
                          defaultValue: "Logs",
                          comment: "Sidebar row label / navigation title for the Logs section")
        case .models:
            return String(localized: "sidebar.models",
                          defaultValue: "Models",
                          comment: "Sidebar row label / navigation title for the Models section")
        case .downloads:
            return String(localized: "sidebar.downloads",
                          defaultValue: "Downloads",
                          comment: "Sidebar row label / navigation title for the Downloads section")
        case .integrations:
            return String(localized: "sidebar.integrations",
                          defaultValue: "Integrations",
                          comment: "Sidebar row label / navigation title for the Integrations section")
        case .throughputBench:
            return String(localized: "sidebar.throughputBench",
                          defaultValue: "Throughput",
                          comment: "Sidebar row label / navigation title for the Throughput benchmark section")
        case .contextBench:
            return String(localized: "sidebar.contextBench",
                          defaultValue: "Context",
                          comment: "Sidebar row label / navigation title for the Context benchmark section")
        case .safety:
            return String(localized: "sidebar.safety",
                          defaultValue: "Safety",
                          comment: "Sidebar row label / navigation title for the Safety section")
        case .about:
            return String(localized: "sidebar.about",
                          defaultValue: "About BigRabbit",
                          comment: "Sidebar row label / navigation title for the About section")
        }
    }

    /// One line under the page title saying what the screen is for.
    var tagline: String {
        switch self {
        case .status:
            return String(localized: "page.status.tagline", defaultValue: "What the server is doing right now.",
                          comment: "Line under the Status page title")
        case .appearance:
            return String(localized: "page.appearance.tagline", defaultValue: "The menu bar items and the Dock icon.",
                          comment: "Line under the Appearance page title")
        case .server:
            return String(localized: "page.server.tagline", defaultValue: "Where it listens, what it loads and where it keeps things.",
                          comment: "Line under the Server page title")
        case .logs:
            return String(localized: "page.logs.tagline", defaultValue: "The server's recent output.",
                          comment: "Line under the Logs page title")
        case .models:
            return String(localized: "page.models.tagline", defaultValue: "Load, unload and tune what is on disk.",
                          comment: "Line under the Models page title")
        case .downloads:
            return String(localized: "page.downloads.tagline", defaultValue: "Fetch MLX and GGUF models from Hugging Face or ModelScope.",
                          comment: "Line under the Downloads page title")
        case .integrations:
            return String(localized: "page.integrations.tagline", defaultValue: "Point a coding agent at this server.",
                          comment: "Line under the Integrations page title")
        case .throughputBench:
            return String(localized: "page.throughput.tagline", defaultValue: "How fast a model reads prompts and writes answers.",
                          comment: "Line under the Throughput benchmark page title")
        case .contextBench:
            return String(localized: "page.context.tagline", defaultValue: "How long a prompt this Mac can hold for a model.",
                          comment: "Line under the Context benchmark page title")
        case .safety:
            return String(localized: "page.safety.tagline", defaultValue: "Review requests for injected instructions and risky tool calls.",
                          comment: "Line under the Safety page title")
        case .about:
            return String(localized: "page.about.tagline", defaultValue: "Version, credits and licences.",
                          comment: "Line under the About page title")
        }
    }

    var symbol: String {
        switch self {
        case .server:          return "server.rack"
        case .status:          return "gauge.with.dots.needle.50percent"
        case .appearance:      return "paintbrush"
        case .logs:            return "scroll"
        case .models:          return "cube.transparent"
        case .downloads:       return "icloud.and.arrow.down"
        case .integrations:    return "powerplug"
        case .throughputBench: return "speedometer"
        case .contextBench:    return "ruler"
        case .safety:          return "checkmark.shield"
        case .about:           return "info.circle"
        }
    }

    /// True when the screen wants to fill the content area vertically rather
    /// than ride inside the default outer scroll view. The Logs pane uses
    /// this so its monospace text block grows with the window.
    var fillsContentArea: Bool {
        switch self {
        case .logs: return true
        default:    return false
        }
    }
}
