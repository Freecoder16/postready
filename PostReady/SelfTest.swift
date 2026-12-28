#if DEBUG
import WebKit

/// Only in test builds, and only when started with -selftest: edits and saves the sample video, then writes what happened to a file.
enum SelfTest {
    static func attach(to web: WKWebView) {
        guard ProcessInfo.processInfo.arguments.contains("-selftest") else { return }
        web.configuration.userContentController.add(Catcher(), name: "selftest")
        let js = """
        addEventListener('load',async()=>{const T0=Date.now(),R=[],say=m=>{R.push(((Date.now()-T0)/1000).toFixed(1)+'s '+m);webkit.messageHandlers.selftest.postMessage(R.join('\\n'))};
        addEventListener('error',e=>say('ERROR '+e.message));addEventListener('unhandledrejection',e=>say('REJECT '+(e.reason&&(e.reason.message||e.reason.code)||e.reason)));
        const w=ms=>new Promise(r=>setTimeout(r,ms)),until=async(f,ms,n)=>{const t=Date.now();while(!f()){if(Date.now()-t>ms){say('TIMEOUT '+n);throw Error(n)}await w(200)}},$=i=>document.getElementById(i),app=$('app');
        try{say('secure '+isSecureContext+' videoenc '+!!self.VideoEncoder+' audiodec '+!!self.AudioDecoder+' audioenc '+!!self.AudioEncoder+' size '+innerWidth+'x'+innerHeight);
        await w(800);$('trysample').click();await until(()=>app.dataset.s==='idle',20000,'open');say('opened');$('edit').click();await until(()=>app.dataset.s==='done',400000,'edit');say('edited: '+$('msg3').textContent);
        say([...document.querySelectorAll('#lines textarea')].map(x=>x.value).join(' | '));$('tosave').click();await until(()=>$('stop').hidden&&document.querySelector('#made li'),200000,'export');say('exported');
        const b=document.querySelector('#made [data-save]');b.click();await w(6000);say('save says: '+(b.textContent||'').trim());say('FINISHED')}catch(e){say('FAILED '+e.message)}});
        """
        web.configuration.userContentController.addUserScript(WKUserScript(source: js, injectionTime: .atDocumentStart, forMainFrameOnly: true))
    }
    final class Catcher: NSObject, WKScriptMessageHandler {
        func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) {
            let f = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("selftest.txt")
            try? String(describing: m.body).write(to: f, atomically: true, encoding: .utf8)
        }
    }
}
#endif
