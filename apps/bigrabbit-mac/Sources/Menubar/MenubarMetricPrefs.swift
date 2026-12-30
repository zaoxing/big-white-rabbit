// Appearance preferences shared by the menubar metric items, the stats
// poller, and the Appearance settings screen. All values live in
// UserDefaults (settings.json is server-owned and never sees these).

import Foundation

enum MenubarMetricPrefs {
    static let averageKey = "menubar.showAverageActivity"
    /// Double seconds. Absent → 1.0; anything outside the picker set is
    /// clamped back to 1.0 so a corrupt write can't stall or spin the poller.
    static let refreshIntervalKey = "menubar.refreshInterval"
    /// Bool, default false = today's auto behavior (Dock icon only while a
    /// window is open). True keeps the Dock icon visible permanently.
    static let showDockIconKey = "showDockIcon"

    static let refreshIntervalChoices: [Double] = [0.5, 1.0, 2.0, 3.0]

    static var refreshInterval: TimeInterval {
        let raw = UserDefaults.standard.object(forKey: refreshIntervalKey) as? Double ?? 1.0
        return refreshIntervalChoices.contains(raw) ? raw : 1.0
    }

    static var showDockIcon: Bool {
        UserDefaults.standard.bool(forKey: showDockIconKey)
    }

    static var enabledMetrics: EnabledMetrics {
        EnabledMetrics(average: UserDefaults.standard.bool(forKey: averageKey))
    }

    // Host-metric bar items (CPU / GPU / MEM). These drive the system
    // sampler, not the server-stats poller.
    static let cpuItemKey = "menubar.showCPU"
    static let gpuItemKey = "menubar.showGPU"
    static let memoryItemKey = "menubar.showMemory"

    static var enabledSystemItems: EnabledSystemItems {
        let defaults = UserDefaults.standard
        return EnabledSystemItems(
            cpu: defaults.bool(forKey: cpuItemKey),
            gpu: defaults.bool(forKey: gpuItemKey),
            memory: defaults.bool(forKey: memoryItemKey)
        )
    }
}

struct EnabledSystemItems: Equatable, Sendable {
    var cpu: Bool
    var gpu: Bool
    var memory: Bool

    var any: Bool { cpu || gpu || memory }
}

/// Which serving-stats items the menu bar shows. Only the since-start
/// average (AVG) exists: the server reports no per-request progress.
struct EnabledMetrics: Equatable, Sendable {
    var average: Bool

    var any: Bool { average }
}
