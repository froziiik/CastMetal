import AppKit
import Foundation

struct GitHubReleaseInfo: Decodable, Sendable {
    let tag_name: String
    let html_url: String
}

/// Checks GitHub Releases (`froziiik/CastMetal`) for newer versions on demand.
@MainActor
enum UpdateChecker {
    private static let latestReleaseAPI = URL(string: "https://api.github.com/repos/froziiik/CastMetal/releases/latest")!

    static func currentAppVersion() -> String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1.0.0"
    }

    static func isNewer(remote: String, current: String) -> Bool {
        let r = parseVersion(remote)
        let c = parseVersion(current)
        let count = max(r.count, c.count)
        for i in 0..<count {
            let rv = i < r.count ? r[i] : 0
            let cv = i < c.count ? c[i] : 0
            if rv != cv { return rv > cv }
        }
        return false
    }

    private static func parseVersion(_ version: String) -> [Int] {
        let cleaned = version.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "vV"))
        return cleaned.split(separator: ".").map { Int($0) ?? 0 }
    }

    static func checkForUpdates() async {
        var request = URLRequest(url: latestReleaseAPI)
        request.setValue("CastMetal/\(currentAppVersion())", forHTTPHeaderField: "User-Agent")
        request.timeoutInterval = 10

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            let release = try JSONDecoder().decode(GitHubReleaseInfo.self, from: data)
            let current = currentAppVersion()

            let alert = NSAlert()
            if isNewer(remote: release.tag_name, current: current) {
                alert.messageText = "CastMetal \(release.tag_name) is Available"
                alert.informativeText = "You are currently running version \(current). Open GitHub Releases to download the latest universal DMG."
                alert.alertStyle = .informational
                alert.addButton(withTitle: "Download Update")
                alert.addButton(withTitle: "Later")
                if alert.runModal() == .alertFirstButtonReturn,
                   let url = URL(string: release.html_url) {
                    NSWorkspace.shared.open(url)
                }
            } else {
                alert.messageText = "CastMetal is Up to Date"
                alert.informativeText = "You are running the latest version (\(current))."
                alert.alertStyle = .informational
                alert.addButton(withTitle: "OK")
                alert.runModal()
            }
        } catch {
            let alert = NSAlert()
            alert.messageText = "Unable to Check for Updates"
            alert.informativeText = error.localizedDescription
            alert.alertStyle = .warning
            alert.addButton(withTitle: "OK")
            alert.runModal()
        }
    }
}
