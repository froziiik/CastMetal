import Foundation
import IOKit.pwr_mgt

/// Prevents macOS display sleep and dimming while an HDMI capture signal is active.
@MainActor
final class PowerAssertionManager {
    private var assertionID: IOPMAssertionID = 0
    private var isActive = false

    func setPreventDisplaySleep(_ active: Bool) {
        if active {
            acquireIfNeeded()
        } else {
            releaseIfNeeded()
        }
    }

    private func acquireIfNeeded() {
        guard !isActive else { return }
        var id: IOPMAssertionID = 0
        let reason = "CastMetal HDMI capture session active" as CFString
        let result = IOPMAssertionCreateWithName(
            kIOPMAssertionTypePreventUserIdleDisplaySleep as CFString,
            IOPMAssertionLevel(kIOPMAssertionLevelOn),
            reason,
            &id
        )
        if result == kIOReturnSuccess {
            assertionID = id
            isActive = true
        }
    }

    private func releaseIfNeeded() {
        guard isActive else { return }
        IOPMAssertionRelease(assertionID)
        assertionID = 0
        isActive = false
    }

    deinit {
        if isActive {
            IOPMAssertionRelease(assertionID)
        }
    }
}
