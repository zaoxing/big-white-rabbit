// The Status screen derives a few values that each have a single point of
// failure: the thermal-state → severity mapping, the cache-efficiency ratio
// printed as a percentage, the model-memory figures, and the bytes → GB
// formatter behind the memory rows. These tests pin those mappings so an SDK
// roll or a server-side change of unit can't quietly change what the UI
// prints.

import XCTest
@testable import BigRabbit

final class SystemMetricsTests: XCTestCase {

    // MARK: - Thermal severity mapping

    func testThermalSeverityNominal() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .nominal),
            .nominal
        )
    }

    func testThermalSeverityFair() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .fair),
            .fair
        )
    }

    func testThermalSeveritySerious() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .serious),
            .serious
        )
    }

    func testThermalSeverityCritical() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .critical),
            .critical
        )
    }

    func testThermalLabelsMatchSeverity() {
        XCTAssertEqual(SystemMetricsPoller.label(for: .nominal),  "Nominal")
        XCTAssertEqual(SystemMetricsPoller.label(for: .fair),     "Fair")
        XCTAssertEqual(SystemMetricsPoller.label(for: .serious),  "Serious")
        XCTAssertEqual(SystemMetricsPoller.label(for: .critical), "Critical")
    }

    // MARK: - Status screen figures

    func testCacheEfficiencyRatioPrintsAsPercentage() {
        // The server sends cached / prompt tokens as a 0–1 ratio. Printed
        // unscaled, a 60% hit rate read as "0.6%".
        XCTAssertEqual(StatusScreenVM.cacheEfficiencyText(0.6), "60.0%")
        XCTAssertEqual(StatusScreenVM.cacheEfficiencyText(0), "0.0%")
        XCTAssertEqual(StatusScreenVM.cacheEfficiencyText(1), "100.0%")
        XCTAssertEqual(StatusScreenVM.cacheEfficiencyText(0.1234), "12.3%")
    }

    func testCacheEfficiencyStaysWithinZeroToHundred() {
        XCTAssertEqual(StatusScreenVM.cacheEfficiencyText(1.5), "100.0%")
        XCTAssertEqual(StatusScreenVM.cacheEfficiencyText(-0.2), "0.0%")
    }

    func testModelMemoryShowsResidentOfBudget() {
        let memory = StatsDTO.MemoryDTO(residentBytes: 12 * 1_073_741_824,
                                        budgetBytes: 48 * 1_073_741_824)
        XCTAssertEqual(StatusScreenVM.modelMemoryText(memory), "12.0 / 48.0 GB")
        XCTAssertEqual(StatusScreenVM.modelMemoryProgress(memory), 0.25, accuracy: 0.0001)
    }

    func testModelMemoryWithoutABlockOrBudget() {
        // A single-model server sends no memory block.
        XCTAssertEqual(StatusScreenVM.modelMemoryText(nil), "—")
        XCTAssertEqual(StatusScreenVM.modelMemoryProgress(nil), 0)
        let noBudget = StatsDTO.MemoryDTO(residentBytes: 1_073_741_824, budgetBytes: 0)
        XCTAssertEqual(StatusScreenVM.modelMemoryProgress(noBudget), 0)
    }

    // MARK: - Byte formatters

    func testFormatBytesAsGibUsesBinaryUnits() {
        XCTAssertEqual(SystemMetricsPoller.formatBytesAsGiB(51_539_607_552), "48.0")
        XCTAssertEqual(SystemMetricsPoller.formatBytesAsGiB(2_684_354_560), "2.5")
    }
}
