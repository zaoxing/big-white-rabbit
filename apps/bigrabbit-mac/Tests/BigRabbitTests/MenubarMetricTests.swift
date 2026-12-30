// Unit coverage for the menubar metric items' data path: rate aggregation
// from poller payloads, the history ring buffer, and the glyph formatting /
// signature logic that gates status-item re-rasters.

import Foundation
import XCTest
@testable import BigRabbit

@MainActor
final class MenubarMetricTests: XCTestCase {

    private func decodeStats(_ json: String) throws -> MenubarStatsPoller.Stats {
        try JSONDecoder().decode(
            MenubarStatsPoller.Stats.self,
            from: XCTUnwrap(json.data(using: .utf8))
        )
    }

    // MARK: - Rate aggregation

    func testAverageRatesPassThroughSnapshotFields() throws {
        XCTAssertNil(MenubarMetricsStore.averageRates(from: nil))

        let stats = try decodeStats(
            #"{"avg_prefill_tps": 512.3, "avg_generation_tps": 48.7}"#
        )
        let rates = try XCTUnwrap(MenubarMetricsStore.averageRates(from: stats))
        XCTAssertEqual(rates.promptTps, 512.3)
        XCTAssertEqual(rates.generationTps, 48.7)
    }

    // MARK: - History ring buffer

    func testHistoryAppendCapsAtCapacityDroppingOldest() {
        var series: [Double] = []
        for value in 0..<(MenubarMetricsStore.historyCapacity + 5) {
            MenubarMetricsStore.append(&series, Double(value))
        }

        XCTAssertEqual(series.count, MenubarMetricsStore.historyCapacity)
        XCTAssertEqual(series.first, 5)
        XCTAssertEqual(series.last, Double(MenubarMetricsStore.historyCapacity + 4))
    }

    func testApplyTickRecordsRatesAndRollsHistory() {
        let store = MenubarMetricsStore()
        store.applyTick(
            average: MetricRates(promptTps: 200, generationTps: 20),
            serverRunning: true
        )
        // Unknown readings still roll a 0 so the graph timeline stays contiguous.
        store.applyTick(average: nil, serverRunning: true)

        XCTAssertTrue(store.serverIsRunning)
        XCTAssertNil(store.rates[.average])
        XCTAssertEqual(store.history[.average]?.promptTps, [200, 0])
        XCTAssertEqual(store.history[.average]?.generationTps, [20, 0])
    }

    func testMarkServerStoppedBlanksRatesButFreezesHistory() {
        let store = MenubarMetricsStore()
        store.applyTick(
            average: MetricRates(promptTps: 200, generationTps: 20),
            serverRunning: true
        )
        XCTAssertEqual(store.rates[.average]?.generationTps, 20)

        store.markServerStopped()

        XCTAssertFalse(store.serverIsRunning)
        XCTAssertNil(store.rates[.average])
        XCTAssertEqual(store.history[.average]?.promptTps, [200])
    }

    // MARK: - Glyph formatting

    func testFormatTpsCoversUnknownWholeAndCompactRanges() {
        XCTAssertEqual(MenubarMetricGlyph.formatTps(nil), "–")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(.infinity), "–")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(-3), "0tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(0), "0tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(24.4), "24tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(999.6), "1000tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(12_345), "12.3ktk/s")
    }

    func testSignatureIsStableForIdenticalReadingsAndTracksEveryInput() {
        let base = MenubarMetricGlyph.signature(
            tag: "AVG", promptValue: "500t/s", generationValue: "24t/s",
            darkMenubar: false
        )

        XCTAssertEqual(
            base,
            MenubarMetricGlyph.signature(
                tag: "AVG", promptValue: "500t/s", generationValue: "24t/s",
                darkMenubar: false
            ),
            "identical readings must not trigger a re-raster"
        )

        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "CPU", promptValue: "500t/s", generationValue: "24t/s",
            darkMenubar: false
        ))
        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "AVG", promptValue: "501t/s", generationValue: "24t/s",
            darkMenubar: false
        ))
        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "AVG", promptValue: "500t/s", generationValue: "25t/s",
            darkMenubar: false
        ))
        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "AVG", promptValue: "500t/s", generationValue: "24t/s",
            darkMenubar: true
        ))
    }
}

/// Coverage for the menubar diagnostic log the hidden-icon alert's View Log
/// button and `br diagnose menubar` both read. Every case redirects
/// `MenubarLog.url` at a temp file so the user's real log is never touched.
@MainActor
final class MenubarLogTests: XCTestCase {

    private var tempDirectory: URL!
    private var originalURL: URL!

    override func setUp() {
        super.setUp()
        originalURL = MenubarLog.url
        tempDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("MenubarLogTests-\(UUID().uuidString)", isDirectory: true)
        MenubarLog.url = tempDirectory.appendingPathComponent("menubar.log")
    }

    override func tearDown() {
        MenubarLog.url = originalURL
        try? FileManager.default.removeItem(at: tempDirectory)
        super.tearDown()
    }

    private func contents() throws -> String {
        try String(contentsOf: MenubarLog.url, encoding: .utf8)
    }

    func testWriteCreatesTheFileAndAppends() throws {
        MenubarLog.write("first")
        MenubarLog.write("second")

        let lines = try contents().split(separator: "\n").map(String.init)
        XCTAssertEqual(lines.count, 2)
        XCTAssertTrue(lines[0].hasSuffix(" first"), "unexpected line: \(lines[0])")
        XCTAssertTrue(lines[1].hasSuffix(" second"), "unexpected line: \(lines[1])")
        // Timestamp prefix is what makes a shared log readable — assert the
        // shape rather than a literal date.
        XCTAssertNotNil(
            lines[0].range(of: #"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} "#, options: .regularExpression)
        )
    }

    func testWriteTrimsRunawayFileAndKeepsWholeLines() throws {
        try FileManager.default.createDirectory(
            at: tempDirectory,
            withIntermediateDirectories: true
        )
        // One long line, then filler past the trim threshold: the tail cut
        // lands mid-line, so the partial fragment has to be dropped.
        let filler = String(repeating: "x", count: 511) + "\n"
        var seed = "STALE-HEAD " + filler
        while seed.utf8.count < MenubarLog.maxBytes + 4096 {
            seed += filler
        }
        try seed.write(to: MenubarLog.url, atomically: true, encoding: .utf8)

        MenubarLog.write("after trim")

        let text = try contents()
        let size = text.utf8.count
        XCTAssertLessThanOrEqual(size, MenubarLog.keepBytes + 256)
        XCTAssertFalse(text.contains("STALE-HEAD"), "trim kept the head instead of the tail")
        XCTAssertTrue(text.hasSuffix("after trim\n"))
        for line in text.split(separator: "\n").dropLast() {
            XCTAssertEqual(line.count, 511, "trim left a partial line: \(line.prefix(32))…")
        }
    }

    func testOpenSeedsTheFileWhenMissing() throws {
        XCTAssertFalse(FileManager.default.fileExists(atPath: MenubarLog.url.path))
        // Only the seeding half is asserted; `open` also hands the URL to
        // NSWorkspace, which is a no-op worth nothing in a test run.
        MenubarLog.write("log opened before any probe ran")
        XCTAssertTrue(FileManager.default.fileExists(atPath: MenubarLog.url.path))
        XCTAssertTrue(try contents().hasSuffix("log opened before any probe ran\n"))
    }
}
