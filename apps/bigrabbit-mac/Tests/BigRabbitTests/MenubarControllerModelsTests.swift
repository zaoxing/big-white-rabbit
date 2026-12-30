import XCTest
@testable import BigRabbit

final class MenubarControllerModelsTests: XCTestCase {

    // MARK: - toggleState

    func testToggleStateUnloadingTakesPrecedenceOverLoaded() {
        let model = makeModel("a", loaded: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: ["a"], loading: []),
            .unloading
        )
    }

    func testToggleStateUnloadingTakesPrecedenceOverLoading() {
        let model = makeModel("a", isLoading: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: ["a"], loading: ["a"]),
            .unloading
        )
    }

    func testToggleStateLoadingWhenModelIsLoading() {
        let model = makeModel("a", isLoading: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: []),
            .loading
        )
    }

    func testToggleStateLoadingWhenLoadIsPendingLocally() {
        let model = makeModel("a")
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: ["a"]),
            .loading
        )
    }

    func testToggleStateUnloadWhenLoaded() {
        let model = makeModel("a", loaded: true)
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: []),
            .unload
        )
    }

    func testToggleStateLoadWhenIdle() {
        let model = makeModel("a")
        XCTAssertEqual(
            MenubarController.toggleState(for: model, unloading: [], loading: []),
            .load
        )
    }

    // MARK: - reconcileUnloading

    func testReconcileUnloadingKeepsOnlyStillLoadedIDs() {
        let models = [makeModel("a", loaded: true), makeModel("b", loaded: false)]
        XCTAssertEqual(
            MenubarController.reconcileUnloading(["a", "b"], against: models),
            ["a"]
        )
    }

    func testReconcileUnloadingDropsUnknownIDs() {
        let models = [makeModel("a", loaded: true)]
        XCTAssertEqual(
            MenubarController.reconcileUnloading(["x"], against: models),
            []
        )
    }

    func testReconcileUnloadingEmptyStaysEmpty() {
        let models = [makeModel("a", loaded: true)]
        XCTAssertEqual(
            MenubarController.reconcileUnloading([], against: models),
            []
        )
    }

    // MARK: - reconcileLoading

    func testReconcileLoadingKeepsUnacknowledgedIDs() {
        let models = [makeModel("a")]
        XCTAssertEqual(
            MenubarController.reconcileLoading(["a"], against: models),
            ["a"]
        )
    }

    func testReconcileLoadingDropsOnceServerReportsLoading() {
        let models = [makeModel("a", isLoading: true)]
        XCTAssertEqual(
            MenubarController.reconcileLoading(["a"], against: models),
            []
        )
    }

    func testReconcileLoadingDropsOnceLoaded() {
        let models = [makeModel("a", loaded: true)]
        XCTAssertEqual(
            MenubarController.reconcileLoading(["a"], against: models),
            []
        )
    }

    func testReconcileLoadingDropsUnknownIDs() {
        XCTAssertEqual(
            MenubarController.reconcileLoading(["x"], against: [makeModel("a")]),
            []
        )
    }

    // MARK: - visibleMenuModels

    func testVisibleMenuModelsDropsVirtualEntries() {
        let models = [
            makeModel("a"),
            makeModel("markitdown", loaded: true, virtual: true),
        ]
        XCTAssertEqual(
            MenubarController.visibleMenuModels(models).map(\.id),
            ["a"]
        )
    }

    // MARK: - partitionForMenu

    func testPartitionForMenuSplitsLoadedAndLibrary() {
        let models = [
            makeModel("c"),
            makeModel("b", loaded: true),
            makeModel("a"),
            makeModel("d", isLoading: true),
        ]
        let (loaded, library) = MenubarController.partitionForMenu(models)
        XCTAssertEqual(loaded.map(\.id), ["b", "d"])
        XCTAssertEqual(library.map(\.id), ["a", "c"])
    }

    // MARK: - modelMenuTitle

    func testModelMenuTitlePrefersDisplayName() {
        XCTAssertEqual(
            MenubarController.modelMenuTitle(for: makeModel("org/model", displayName: "Model")),
            "Model"
        )
    }

    func testModelMenuTitleFallsBackToID() {
        XCTAssertEqual(
            MenubarController.modelMenuTitle(for: makeModel("org/model", loaded: true)),
            "org/model"
        )
    }

    // MARK: - ModelDTO.sizeLabel

    func testSizeLabelWhileLoadingUsesEstimated() {
        let model = makeModel("a", isLoading: true,
                              estimatedSizeFormatted: "10 GB", actualSizeFormatted: "9 GB")
        XCTAssertEqual(model.sizeLabel, "10 GB")
    }

    func testSizeLabelLoadedPrefersActual() {
        let model = makeModel("a", loaded: true,
                              estimatedSizeFormatted: "10 GB", actualSizeFormatted: "9 GB")
        XCTAssertEqual(model.sizeLabel, "9 GB")
    }

    func testSizeLabelLoadedWithoutActualUsesEstimated() {
        let model = makeModel("a", loaded: true, estimatedSizeFormatted: "10 GB")
        XCTAssertEqual(model.sizeLabel, "10 GB")
    }

    func testSizeLabelEmptyWhenNoSizes() {
        XCTAssertEqual(makeModel("a", loaded: true).sizeLabel, "")
    }

    // MARK: - Helpers

    private func makeModel(
        _ id: String,
        displayName: String? = nil,
        loaded: Bool = false,
        isLoading: Bool = false,
        virtual: Bool = false,
        estimatedSizeFormatted: String? = nil,
        actualSizeFormatted: String? = nil
    ) -> ModelDTO {
        ModelDTO(
            id: id,
            displayName: displayName,
            modelPath: nil,
            loaded: loaded,
            isLoading: isLoading,
            estimatedSize: 0,
            estimatedSizeFormatted: estimatedSizeFormatted,
            actualSize: nil,
            actualSizeFormatted: actualSizeFormatted,
            isDefault: nil,
            engineType: nil,
            modelType: nil,
            configModelType: nil,
            modelContextLength: nil,
            thinkingDefault: nil,
            dflashCompatible: nil,
            dflashCompatibilityReason: nil,
            dflashSsdCacheAvailable: nil,
            mtpCompatible: nil,
            mtpCompatibilityReason: nil,
            qwen4PleSsdOffloadSupported: nil,
            qwen4PleSsdOffloadForced: nil,
            qwen4PleResidentBytes: nil,
            qwen4PleMmapBytes: nil,
            virtual: virtual
        )
    }
}
