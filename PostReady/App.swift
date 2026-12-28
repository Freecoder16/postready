import AVFoundation
import Photos
import UIKit
import WebKit

@main
final class AppDelegate: UIResponder, UIApplicationDelegate {
    func application(_ app: UIApplication, didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]?) -> Bool {
        // Lets people hear their video even when the ring switch is on silent.
        try? AVAudioSession.sharedInstance().setCategory(.playback)
        return true
    }
}

final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?
    func scene(_ scene: UIScene, willConnectTo session: UISceneSession, options: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene else { return }
        let w = UIWindow(windowScene: scene)
        w.overrideUserInterfaceStyle = .light
        w.rootViewController = EditorController()
        w.makeKeyAndVisible()
        window = w
    }
    func sceneDidBecomeActive(_ scene: UIScene) { UIApplication.shared.isIdleTimerDisabled = true }
    func sceneWillResignActive(_ scene: UIScene) { UIApplication.shared.isIdleTimerDisabled = false }
}

/// Shows the PostReady editor, which is packed inside the app. Videos never leave the device.
final class EditorController: UIViewController, WKNavigationDelegate, WKUIDelegate {
    static let scheme = "postready"
    static let home = URL(string: "postready://app/index.html#editor")!
    private let saver = Saver()
    private var web: WKWebView!

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .white
        let c = WKWebViewConfiguration()
        c.setURLSchemeHandler(PackedFiles(), forURLScheme: Self.scheme)
        c.allowsInlineMediaPlayback = true
        c.mediaTypesRequiringUserActionForPlayback = []
        // The editor hands finished videos over in pieces. prompt() is the only call a page can make that waits for an answer.
        let bridge = """
        window.KTAndroid={begin:(n,t)=>prompt('postready:begin',n)==='1',add:b=>prompt('postready:add',b)==='1',end:()=>prompt('postready:end','')==='1',cancel:()=>{prompt('postready:cancel','')}};
        """
        c.userContentController.addUserScript(WKUserScript(source: bridge, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        web = WKWebView(frame: .zero, configuration: c)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.isOpaque = false
        web.backgroundColor = .white
        web.scrollView.bounces = false
        web.scrollView.contentInsetAdjustmentBehavior = .never
        web.allowsLinkPreview = false
        web.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(web)
        let safe = view.safeAreaLayoutGuide
        NSLayoutConstraint.activate([
            web.topAnchor.constraint(equalTo: safe.topAnchor), web.bottomAnchor.constraint(equalTo: safe.bottomAnchor),
            web.leadingAnchor.constraint(equalTo: safe.leadingAnchor), web.trailingAnchor.constraint(equalTo: safe.trailingAnchor)
        ])
        #if DEBUG
        web.isInspectable = true
        SelfTest.attach(to: web)
        #endif
        web.load(URLRequest(url: Self.home))
    }

    override var preferredStatusBarStyle: UIStatusBarStyle { .darkContent }

    /// If the device runs out of memory the page stops. Open it again; the editor then uses its lighter listening tools.
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        saver.cancel()
        webView.load(URLRequest(url: Self.home))
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url, let scheme = url.scheme?.lowercased() else { return decisionHandler(.cancel) }
        if [Self.scheme, "blob", "about"].contains(scheme) { return decisionHandler(.allow) }
        if action.navigationType == .linkActivated, ["https", "mailto"].contains(scheme) { UIApplication.shared.open(url) }
        decisionHandler(.cancel)
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping @MainActor @Sendable (String?) -> Void) {
        guard frame.isMainFrame, frame.securityOrigin.`protocol` == Self.scheme else { return completionHandler(nil) }
        let answer = { (ok: Bool) in completionHandler(ok ? "1" : "0") }
        switch prompt {
        case "postready:begin": answer(saver.begin(name: defaultText ?? ""))
        case "postready:add": answer(saver.add(defaultText ?? ""))
        case "postready:cancel": saver.cancel(); answer(true)
        case "postready:end":
            saver.end { [weak self] result in
                if result == .notAllowed { self?.explainPhotos() }
                answer(result == .saved)
            }
        default: completionHandler(nil)
        }
    }

    private func explainPhotos() {
        let a = UIAlertController(title: "PostReady can’t save to Photos", message: "Turn on Photos for PostReady in Settings, then save again.", preferredStyle: .alert)
        a.addAction(UIAlertAction(title: "Not now", style: .cancel))
        a.addAction(UIAlertAction(title: "Open Settings", style: .default) { _ in
            if let u = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(u) }
        })
        present(a, animated: true)
    }
}

/// Puts finished videos in the Photos library. It can only add videos, never look at the library.
final class Saver {
    enum Result { case saved, failed, notAllowed }
    private var file: URL?
    private var out: FileHandle?

    func begin(name: String) -> Bool {
        cancel()
        let safe = name.components(separatedBy: CharacterSet(charactersIn: "/\\:")).joined(separator: " ")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let f = dir.appendingPathComponent(safe.isEmpty ? "PostReady.mp4" : safe)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            guard FileManager.default.createFile(atPath: f.path, contents: nil) else { return false }
            out = try FileHandle(forWritingTo: f)
            file = f
            return true
        } catch { return false }
    }

    func add(_ base64: String) -> Bool {
        guard let out, let d = Data(base64Encoded: base64) else { return false }
        do { try out.write(contentsOf: d); return true } catch { return false }
    }

    func end(_ done: @escaping (Result) -> Void) {
        guard let file else { return done(.failed) }
        try? out?.close()
        out = nil
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                return DispatchQueue.main.async { self.cancel(); done(.notAllowed) }
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: file)
            }, completionHandler: { ok, _ in
                DispatchQueue.main.async { self.cancel(); done(ok ? .saved : .failed) }
            })
        }
    }

    func cancel() {
        try? out?.close()
        out = nil
        if let file { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
        file = nil
    }
}

/// Gives the page the files that are packed inside the app, from the "www" folder.
final class PackedFiles: NSObject, WKURLSchemeHandler {
    private let root = Bundle.main.resourceURL!.appendingPathComponent("www", isDirectory: true).standardizedFileURL
    private let types = ["html": "text/html", "js": "text/javascript", "mjs": "text/javascript", "json": "application/json", "wasm": "application/wasm", "mp4": "video/mp4", "jpg": "image/jpeg", "png": "image/png", "woff2": "font/woff2", "txt": "text/plain", "webmanifest": "application/manifest+json"]

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url else { return task.didFailWithError(URLError(.badURL)) }
        let path = url.path.isEmpty || url.path == "/" ? "/index.html" : url.path
        let file = root.appendingPathComponent(String(path.dropFirst())).standardizedFileURL
        guard file.path.hasPrefix(root.path + "/"), let data = try? Data(contentsOf: file, options: .mappedIfSafe) else {
            return reply(task, url, 404, [:], Data())
        }
        var head = ["Content-Type": types[file.pathExtension.lowercased()] ?? "application/octet-stream", "Accept-Ranges": "bytes", "Cache-Control": "no-cache"]
        guard let range = task.request.value(forHTTPHeaderField: "Range"), range.hasPrefix("bytes="), range.count > 6 else {
            return reply(task, url, 200, head, data)
        }
        // Video players ask for one part of a file at a time.
        let n = data.count
        let p = range.dropFirst(6).split(separator: ",")[0].split(separator: "-", maxSplits: 1, omittingEmptySubsequences: false).map { Int($0) }
        let first = p[0] ?? max(0, n - ((p.count > 1 ? p[1] : nil) ?? n))
        let last = p[0] == nil ? n - 1 : min(n - 1, (p.count > 1 ? p[1] : nil) ?? n - 1)
        guard first >= 0, first <= last else {
            head["Content-Range"] = "bytes */\(n)"
            return reply(task, url, 416, head, Data())
        }
        head["Content-Range"] = "bytes \(first)-\(last)/\(n)"
        reply(task, url, 206, head, data.subdata(in: first..<(last + 1)))
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}

    private func reply(_ task: WKURLSchemeTask, _ url: URL, _ code: Int, _ head: [String: String], _ body: Data) {
        var h = head
        h["Content-Length"] = String(body.count)
        task.didReceive(HTTPURLResponse(url: url, statusCode: code, httpVersion: "HTTP/1.1", headerFields: h)!)
        task.didReceive(body)
        task.didFinish()
    }
}
