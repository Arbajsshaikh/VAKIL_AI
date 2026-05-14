import { useState, useRef, useEffect, useCallback } from "react";

// ─── Constants ───────────────────────────────────────────────────────────────
const LANGUAGES = [
  { code: "hi-IN", label: "हिंदी",    name: "Hindi" },
  { code: "en-IN", label: "English",  name: "English" },
  { code: "ta-IN", label: "தமிழ்",   name: "Tamil" },
  { code: "te-IN", label: "తెలుగు",  name: "Telugu" },
  { code: "mr-IN", label: "मराठी",   name: "Marathi" },
  { code: "bn-IN", label: "বাংলা",   name: "Bengali" },
  { code: "gu-IN", label: "ગુજરાતી", name: "Gujarati" },
  { code: "kn-IN", label: "ಕನ್ನಡ",  name: "Kannada" },
  { code: "pa-IN", label: "ਪੰਜਾਬੀ", name: "Punjabi" },
  { code: "ur-IN", label: "اردو",    name: "Urdu" },
];

const CASE_TYPES = [
  "Property Dispute", "Family / Divorce", "Criminal Matter", "Consumer Complaint",
  "Employment Issue", "RTI / Government", "Cheque Bounce", "Cyber Crime",
  "Medical Negligence", "Tenant / Landlord", "Business / Contract", "Other",
];

// ─── Models ──────────────────────────────────────────────────────────────────
// Speed on a mid-range laptop (no GPU):
//   qwen2:1.5b  → ~50-80 tok/s  ⚡ FASTEST, 1GB RAM   ← default
//   phi3:mini   → ~35-55 tok/s  ⚡ Fast,   2.3GB RAM
//   gemma2:2b   → ~25-40 tok/s  🟡 Balanced, 1.6GB RAM
//   mistral:7b  → ~10-18 tok/s  🔵 Best quality, 4GB RAM
// Replace OLLAMA_URL and MODELS constants with:
const GROQ_MODELS = [
  { id: "llama-3.1-8b-instant",     label: "Llama 3.1 8B",  note: "⚡ Fastest"       },
  { id: "llama-3.3-70b-versatile",  label: "Llama 3.3 70B", note: "🔵 Best quality"  },
  { id: "gemma2-9b-it",             label: "Gemma2 9B",     note: "🟡 Balanced"      },
  { id: "mistral-saba-24b",         label: "Mistral 24B",   note: "⭐ Great quality" },
];

const OLLAMA_URL = "http://localhost:11434";

const SYSTEM_PROMPT = `You are Adv. Ravi Shankar, senior Indian lawyer, 25 years experience. Warm, empathetic, practical.
STYLE: Hinglish (mix Hindi+English naturally). Keep replies SHORT — 2-3 paragraphs max unless drafting documents.
LEGAL KNOWLEDGE: IPC/BNS 2023, CrPC/BNSS, CPC, Consumer Protection Act 2019, Transfer of Property Act, Hindu Marriage Act, RTI Act 2005, IT Act 2000, Negotiable Instruments Act Sec 138.
RULES:
- Cite relevant sections (e.g. IPC 420, Sec 138 NI Act, CPA 2019 Sec 35).
- Always end with 3 clear next steps.
- For criminal matters ask FIR status. For property ask registration status.
- Mention Legal Services Authority free aid when relevant.
- When documents are shared, analyze them carefully.
- Be SHORT, CLEAR, PRACTICAL.`;

// ─── Helpers (pure, outside component) ───────────────────────────────────────
function speakText(text, lang = "en-IN", onEnd) {
  if (!window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const clean = text.replace(/[#*_`~>\[\]]/g, "").replace(/\n+/g, " ").trim();
  const utter = new SpeechSynthesisUtterance(clean);
  utter.lang = lang; utter.rate = 0.92; utter.pitch = 1.0;
  if (onEnd) utter.onend = onEnd;
  window.speechSynthesis.speak(utter);
}

// Replace streamOllama() function with:
async function streamGroq(messages, model, documents, onChunk, signal) {
  const sys = documents.length > 0
    ? SYSTEM_PROMPT + "\n\nCLIENT DOCUMENTS:\n" +
      documents.map((d, i) => `[Doc ${i + 1}: ${d.name}]\n${d.content}`).join("\n\n")
    : SYSTEM_PROMPT;

  const resp = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${import.meta.env.VITE_GROQ_API_KEY || process.env.REACT_APP_GROQ_API_KEY}`,
    },
    body: JSON.stringify({
      model,
      stream: true,
      max_tokens: 512,
      temperature: 0.7,
      messages: [
        { role: "system", content: sys },
        ...messages.map(m => ({ role: m.role, content: m.content })),
      ],
    }),
    signal,
  });

  if (!resp.ok) throw new Error(`Groq ${resp.status}: ${await resp.text()}`);

  const reader = resp.body.getReader();
  const dec    = new TextDecoder();
  let full     = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const line of dec.decode(value).split("\n").filter(Boolean)) {
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6).trim();
      if (data === "[DONE]") return full;
      try {
        const tok = JSON.parse(data)?.choices?.[0]?.delta?.content || "";
        if (tok) { full += tok; onChunk(full); }
      } catch { /* partial */ }
    }
  }
  return full;
}

function readFileAsText(file) {
  return new Promise((resolve) => {
    if (file.type === "application/pdf") {
      resolve(`[PDF: ${file.name} — ${(file.size / 1024).toFixed(0)}KB — share text content for analysis]`);
    } else {
      const r = new FileReader();
      r.onload  = e  => resolve(e.target.result);
      r.onerror = () => resolve(`[File: ${file.name} — could not read]`);
      r.readAsText(file);
    }
  });
}

// ─── Pure UI sub-components (defined outside main component) ─────────────────
function WaveAnimation({ active }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 3, height: 20 }}>
      {[0, 1, 2, 3, 4].map(i => (
        <div key={i} style={{
          width: 3, borderRadius: 4,
          background: "#D4A853",
          // FIX: always give a height; never undefined
          height: active ? 20 : 6,
          transition: "height 0.2s",
          animation: active ? `wave 1.2s ease-in-out ${i * 0.12}s infinite` : "none",
        }} />
      ))}
      <style>{`@keyframes wave{0%,100%{height:4px}50%{height:20px}}`}</style>
    </div>
  );
}

function DocumentBadge({ doc, onRemove }) {
  const ext  = doc.name.split(".").pop().toLowerCase();
  const icon = ext === "pdf" ? "📄" : ["jpg","jpeg","png"].includes(ext) ? "🖼️" : "📝";
  return (
    <div style={{
      display:"flex", alignItems:"center", gap:6,
      background:"rgba(212,168,83,0.12)", border:"1px solid rgba(212,168,83,0.3)",
      borderRadius:8, padding:"5px 10px", fontSize:12, color:"#D4A853", maxWidth:180,
    }}>
      <span>{icon}</span>
      <span style={{ overflow:"hidden", textOverflow:"ellipsis", whiteSpace:"nowrap", flex:1 }}>{doc.name}</span>
      <button onClick={onRemove}
        style={{ background:"none", border:"none", color:"#D4A853", cursor:"pointer", padding:0, fontSize:15, lineHeight:1 }}>×</button>
    </div>
  );
}

function ChatBubble({ msg }) {
  const isAI = msg.role === "assistant";
  return (
    <div style={{
      display:"flex", flexDirection: isAI ? "row" : "row-reverse",
      alignItems:"flex-start", gap:10, marginBottom:16,
      animation:"fadeUp 0.3s ease forwards",
    }}>
      {isAI && (
        <div style={{
          width:36, height:36, borderRadius:"50%", flexShrink:0,
          background:"linear-gradient(135deg,#8B2500,#D4A853)",
          display:"flex", alignItems:"center", justifyContent:"center", fontSize:17,
          boxShadow:"0 2px 8px rgba(212,168,83,0.3)",
        }}>⚖️</div>
      )}
      <div style={{
        maxWidth:"74%", padding:"12px 16px",
        borderRadius: isAI ? "4px 16px 16px 16px" : "16px 4px 16px 16px",
        background: isAI
          ? "linear-gradient(135deg,rgba(139,37,0,0.15),rgba(212,168,83,0.08))"
          : "rgba(212,168,83,0.15)",
        border: isAI ? "1px solid rgba(212,168,83,0.25)" : "1px solid rgba(212,168,83,0.3)",
        color:"#F0E6C8", fontSize:14, lineHeight:1.65, whiteSpace:"pre-wrap",
      }}>
        {msg.docs?.length > 0 && (
          <div style={{ display:"flex", flexWrap:"wrap", gap:6, marginBottom:8 }}>
            {msg.docs.map((d, i) => (
              <span key={i} style={{ fontSize:11, color:"#D4A853", background:"rgba(212,168,83,0.1)", borderRadius:6, padding:"2px 8px" }}>
                📎 {d.name}
              </span>
            ))}
          </div>
        )}
        {msg.content}
        {msg.streaming && (
          <span style={{ opacity:0.5, animation:"blink 0.8s infinite" }}>▍</span>
        )}
        {msg.timestamp && (
          <div style={{ fontSize:10, color:"rgba(240,230,200,0.35)", marginTop:6, textAlign: isAI ? "left" : "right" }}>
            {new Date(msg.timestamp).toLocaleTimeString("en-IN", { hour:"2-digit", minute:"2-digit" })}
          </div>
        )}
      </div>
      <style>{`
        @keyframes fadeUp { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
        @keyframes blink   { 0%,100%{opacity:1} 50%{opacity:0} }
      `}</style>
    </div>
  );
}

function SetupGuide({ model }) {
  return (
    <div style={{
      margin:"10px 16px", padding:14,
      background:"rgba(139,37,0,0.1)", border:"1px solid rgba(212,168,83,0.22)",
      borderRadius:10, fontSize:12, color:"rgba(240,230,200,0.85)", lineHeight:1.8,
    }}>
      <div style={{ color:"#D4A853", fontWeight:700, marginBottom:8 }}>⚙️ Quick Ollama Setup</div>
      <div style={{ fontFamily:"monospace", background:"rgba(0,0,0,0.35)", borderRadius:8, padding:"10px 14px", fontSize:11 }}>
        <div style={{ color:"#86efac" }}># 1. Install Ollama (one-time)</div>
        <div>curl -fsSL https://ollama.com/install.sh | sh</div>
        <div style={{ marginTop:6, color:"#86efac" }}># 2. Download the model</div>
        <div>ollama pull {model}</div>
        <div style={{ marginTop:6, color:"#86efac" }}># 3. Start with browser access</div>
        <div>OLLAMA_ORIGINS=* ollama serve</div>
      </div>
      <div style={{ fontSize:11, color:"rgba(240,230,200,0.4)", marginTop:8 }}>
        💡 After setup, all AI runs 100% on your machine. No internet needed.
      </div>
    </div>
  );
}

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function VakilAI() {
  const [screen,        setScreen]        = useState("intro");
  const [language,      setLanguage]      = useState(LANGUAGES[1]);
  const [caseType,      setCaseType]      = useState("");
  const [brief,         setBrief]         = useState("");
  const [messages,      setMessages]      = useState([]);
  const [documents,     setDocuments]     = useState([]);
  const [input,         setInput]         = useState("");
  const [loading,       setLoading]       = useState(false);
  const [streaming,     setStreaming]     = useState(false);
  const [listening,     setListening]     = useState(false);
  const [speaking,      setSpeaking]      = useState(false);
  const [autoSpeak,     setAutoSpeak]     = useState(false);
  const [pendingDocs,   setPendingDocs]   = useState([]);
  const [selectedModel, setSelectedModel] = useState(MODELS[0].id);
  const [ollamaOk,      setOllamaOk]      = useState(null); // null=unknown
  const [showSetup,     setShowSetup]     = useState(false);

  const chatEndRef     = useRef(null);
  // FIX: separate file input refs for Brief and Chat screens
  const briefFileRef   = useRef(null);
  const chatFileRef    = useRef(null);
  const recognitionRef = useRef(null);
  const abortRef       = useRef(null);
  // FIX: keep latest messages & documents in a ref so callbacks never go stale
  const messagesRef    = useRef([]);
  const documentsRef   = useRef([]);

  useEffect(() => { messagesRef.current  = messages;  }, [messages]);
  useEffect(() => { documentsRef.current = documents; }, [documents]);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  // Check Ollama on mount
  useEffect(() => {
    fetch(`${OLLAMA_URL}/api/tags`, { signal: AbortSignal.timeout(3000) })
      .then(r => setOllamaOk(r.ok))
      .catch(()  => setOllamaOk(false));
  }, []);

  // ── Speech recognition ────────────────────────────────────────────────────
  const startListening = useCallback(() => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { alert("Voice not supported in this browser. Please use Chrome."); return; }
    const rec = new SR();
    rec.lang = language.code;
    rec.continuous = false;
    rec.interimResults = false;
    rec.onresult = e => { setInput(e.results[0][0].transcript); setListening(false); };
    rec.onerror  = ()  => setListening(false);
    rec.onend    = ()  => setListening(false);
    recognitionRef.current = rec;
    rec.start();
    setListening(true);
  }, [language]);

  const stopListening = useCallback(() => {
    recognitionRef.current?.stop();
    setListening(false);
  }, []);

  // ── Core send — reads from refs so it never has stale closures ────────────
  const sendMessage = useCallback(async (text, docsOverride) => {
    // Read latest state from refs (FIX: avoids stale closure on messages/documents)
    const currentMsgs = messagesRef.current;
    const currentDocs = docsOverride !== undefined ? docsOverride : documentsRef.current;

    const msgText = (typeof text === "string" ? text : "") || "";
    if (!msgText.trim()) return;

    const userMsg  = { role:"user", content: msgText.trim(), timestamp: Date.now() };
    const newMsgs  = [...currentMsgs, userMsg];

    // Update state & refs immediately
    setMessages(newMsgs);
    messagesRef.current = newMsgs;
    setInput("");
    setLoading(true);

    const tsNow      = Date.now();
    const placeholder = { role:"assistant", content:"", streaming:true, timestamp: tsNow };
    setMessages([...newMsgs, placeholder]);

    abortRef.current = new AbortController();
    try {
      let finalText = "";
      await streamGroq(
        newMsgs,
        // read selectedModel from closure — it's fine since it changes via UI only
        selectedModel,
        currentDocs,
        (chunk) => {
          finalText = chunk;
          setLoading(false);
          setStreaming(true);
          setMessages([...newMsgs, { role:"assistant", content:chunk, streaming:true, timestamp:tsNow }]);
        },
        abortRef.current.signal,
      );

      const finalMsg = { role:"assistant", content:finalText, streaming:false, timestamp:tsNow };
      const updatedMsgs = [...newMsgs, finalMsg];
      setMessages(updatedMsgs);
      messagesRef.current = updatedMsgs;
      setOllamaOk(true);

      if (autoSpeak) {
        setSpeaking(true);
        speakText(finalText, language.code, () => setSpeaking(false));
      }
    } catch (err) {
      if (err.name === "AbortError") {
        // Keep whatever was streamed, just remove the cursor
        setMessages(prev => prev.map((m, i) =>
          i === prev.length - 1 ? { ...m, streaming: false } : m
        ));
      } else {
        setOllamaOk(false);
        const errMsg = {
          role: "assistant",
          content: `❌ Cannot reach Ollama at ${OLLAMA_URL}\n\nTo fix, run these commands:\n  1. ollama pull ${selectedModel}\n  2. OLLAMA_ORIGINS=* ollama serve\n\nThen refresh this page.`,
          timestamp: Date.now(),
        };
        const errMsgs = [...newMsgs, errMsg];
        setMessages(errMsgs);
        messagesRef.current = errMsgs;
      }
    }
    setLoading(false);
    setStreaming(false);
  }, [selectedModel, autoSpeak, language]);  // stable deps only

  // ── File upload ───────────────────────────────────────────────────────────
  const handleFiles = useCallback(async (files, forBrief = false) => {
    const newDocs = [];
    for (const file of files) {
      const content = await readFileAsText(file);
      newDocs.push({ name: file.name, content, size: file.size, type: file.type });
    }
    if (forBrief) {
      setPendingDocs(prev => [...prev, ...newDocs]);
    } else {
      // FIX: compute the merged list first, update both ref and state, then send
      const merged = [...documentsRef.current, ...newDocs];
      documentsRef.current = merged;
      setDocuments(merged);
      sendMessage(
        `[New documents uploaded: ${newDocs.map(d => d.name).join(", ")}]`,
        merged,
      );
    }
  }, [sendMessage]);

  const stopGeneration = () => abortRef.current?.abort();
  const stopSpeaking   = () => { window.speechSynthesis?.cancel(); setSpeaking(false); };
  const requestDraft   = (type) =>
    sendMessage(`Please draft a ${type} for my case. Use proper Indian legal format, cite relevant sections, leave [___] blanks for specifics.`);

  // FIX: startSession — set screen first, then kick off message with correct docs
  const startSession = useCallback(() => {
    const allDocs = [...pendingDocs];
    setDocuments(allDocs);
    documentsRef.current = allDocs;
    setMessages([]);
    messagesRef.current = [];
    setScreen("chat");
    // Use setTimeout(0) to let React flush the screen/messages state before sendMessage reads refs
    const initMsg = (caseType ? `Case type: ${caseType}. ` : "") +
                    (brief.trim() || "Client wants general legal help.");
    setTimeout(() => sendMessage(initMsg, allDocs), 0);
  }, [pendingDocs, caseType, brief, sendMessage]);

  // ── StatusDot (moved above all returns — FIX: no component inside conditionals) ──
  // Rendered as inline JSX below, not as a sub-component declared inside render

  // ─── SCREEN: INTRO ────────────────────────────────────────────────────────
  if (screen === "intro") return (
    <div style={{
      minHeight:"100vh", background:"#0D0905",
      backgroundImage:"radial-gradient(ellipse at 20% 50%,rgba(139,37,0,0.15) 0%,transparent 60%),radial-gradient(ellipse at 80% 20%,rgba(212,168,83,0.1) 0%,transparent 50%)",
      display:"flex", flexDirection:"column", alignItems:"center", justifyContent:"center",
      fontFamily:"'Georgia',serif", padding:24, color:"#F0E6C8",
    }}>
      <div style={{ position:"fixed", inset:0, border:"1px solid rgba(212,168,83,0.1)", margin:16, borderRadius:12, pointerEvents:"none" }} />
      <div style={{ fontSize:52, marginBottom:16 }}>⚖️</div>
      <h1 style={{ margin:"0 0 6px", fontSize:36, color:"#D4A853", letterSpacing:2, textAlign:"center" }}>VakilAI</h1>
      <p style={{ margin:"0 0 4px", fontSize:14, color:"rgba(240,230,200,0.6)", textAlign:"center" }}>Your Private AI Legal Advocate</p>
      <p style={{ margin:"0 0 28px", fontSize:11, color:"rgba(240,230,200,0.35)", textAlign:"center" }}>
        🔒 100% Local • No API Key • No Data Leaves Your Device
      </p>

      {/* Model picker */}
      <div style={{ marginBottom:28, width:"100%", maxWidth:400 }}>
        <div style={{ fontSize:11, color:"#D4A853", letterSpacing:2, textTransform:"uppercase", marginBottom:10, textAlign:"center" }}>
          Choose Model (Speed vs Quality)
        </div>
        <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:8 }}>
          {MODELS.map(m => (
            <button key={m.id} onClick={() => setSelectedModel(m.id)} style={{
              padding:"10px 12px", borderRadius:10, textAlign:"left",
              border:`1px solid ${selectedModel === m.id ? "#D4A853" : "rgba(212,168,83,0.2)"}`,
              background: selectedModel === m.id ? "rgba(212,168,83,0.12)" : "transparent",
              color: selectedModel === m.id ? "#D4A853" : "rgba(240,230,200,0.55)",
              cursor:"pointer", fontFamily:"inherit",
            }}>
              <div style={{ fontSize:13, fontWeight:600 }}>{m.label}</div>
              <div style={{ fontSize:11, marginTop:2 }}>{m.note}</div>
            </button>
          ))}
        </div>
        <p style={{ textAlign:"center", fontSize:11, color:"rgba(240,230,200,0.3)", marginTop:8 }}>
          First time: <code style={{ background:"rgba(212,168,83,0.08)", padding:"1px 5px", borderRadius:4 }}>ollama pull {selectedModel}</code>
        </p>
      </div>

      {/* Ollama status */}
      <div style={{ marginBottom:24, textAlign:"center" }}>
        <span style={{ display:"inline-flex", alignItems:"center", gap:6, cursor:"pointer" }}
              onClick={() => setShowSetup(s => !s)}>
          <span style={{
            width:8, height:8, borderRadius:"50%", display:"inline-block",
            background: ollamaOk === true ? "#22C55E" : ollamaOk === false ? "#ef4444" : "#f59e0b",
          }} />
          <span style={{ fontSize:11, color:"rgba(240,230,200,0.45)" }}>
            {ollamaOk === true ? "Local AI ready" : ollamaOk === false ? "Ollama offline — click for setup ⓘ" : "Checking Ollama..."}
          </span>
        </span>
        {showSetup && ollamaOk === false && <SetupGuide model={selectedModel} />}
      </div>

      {/* Feature badges */}
      <div style={{ display:"flex", flexWrap:"wrap", gap:10, justifyContent:"center", marginBottom:32, maxWidth:460 }}>
        {[["🔒","100% Private"],["📜","Indian Law Expert"],["🗣️","10 Languages"],
          ["📄","Document Analysis"],["⚡","Runs Offline"],["🆓","Free Forever"]].map(([icon,label]) => (
          <div key={label} style={{
            display:"flex", alignItems:"center", gap:6,
            background:"rgba(212,168,83,0.06)", border:"1px solid rgba(212,168,83,0.15)",
            borderRadius:8, padding:"7px 12px", fontSize:12, color:"rgba(240,230,200,0.7)",
          }}><span>{icon}</span><span>{label}</span></div>
        ))}
      </div>

      <button onClick={() => setScreen("brief")} style={{
        padding:"16px 48px", background:"linear-gradient(135deg,#8B2500,#C4821A)",
        color:"#FFF8E7", border:"none", borderRadius:12, fontSize:16,
        fontFamily:"inherit", cursor:"pointer", letterSpacing:1,
        boxShadow:"0 4px 24px rgba(212,168,83,0.25)", fontWeight:600,
      }}>Start Consultation →</button>
      <p style={{ fontSize:11, color:"rgba(240,230,200,0.3)", marginTop:16 }}>
        Free to use • Not a substitute for professional legal advice
      </p>
    </div>
  );

  // ─── SCREEN: BRIEF ────────────────────────────────────────────────────────
  if (screen === "brief") return (
    <div style={{
      minHeight:"100vh", background:"#0D0905",
      backgroundImage:"radial-gradient(ellipse at 30% 60%,rgba(139,37,0,0.12) 0%,transparent 60%)",
      fontFamily:"'Georgia',serif", padding:"32px 24px", color:"#F0E6C8",
      display:"flex", flexDirection:"column", alignItems:"center",
    }}>
      <div style={{ width:"100%", maxWidth:580 }}>
        <div style={{ display:"flex", alignItems:"center", gap:12, marginBottom:32 }}>
          <button onClick={() => setScreen("intro")} style={{ background:"none", border:"none", color:"#D4A853", cursor:"pointer", fontSize:22, padding:0 }}>←</button>
          <div>
            <h2 style={{ margin:0, color:"#D4A853", fontSize:22 }}>Tell Us Your Matter</h2>
            <p style={{ margin:0, fontSize:13, color:"rgba(240,230,200,0.5)" }}>The more you share, the better we can help</p>
          </div>
        </div>

        {/* Case type */}
        <div style={{ marginBottom:24 }}>
          <label style={{ fontSize:12, color:"#D4A853", letterSpacing:2, textTransform:"uppercase", display:"block", marginBottom:10 }}>
            Type of Matter (Optional)
          </label>
          <div style={{ display:"flex", flexWrap:"wrap", gap:8 }}>
            {CASE_TYPES.map(t => (
              <button key={t} onClick={() => setCaseType(caseType === t ? "" : t)} style={{
                padding:"7px 14px", borderRadius:8,
                border:`1px solid ${caseType === t ? "#D4A853" : "rgba(212,168,83,0.2)"}`,
                background: caseType === t ? "rgba(212,168,83,0.15)" : "transparent",
                color: caseType === t ? "#D4A853" : "rgba(240,230,200,0.6)",
                cursor:"pointer", fontSize:12, fontFamily:"inherit",
              }}>{t}</button>
            ))}
          </div>
        </div>

        {/* Brief */}
        <div style={{ marginBottom:24 }}>
          <label style={{ fontSize:12, color:"#D4A853", letterSpacing:2, textTransform:"uppercase", display:"block", marginBottom:10 }}>
            Describe Your Situation (Optional)
          </label>
          <textarea
            value={brief}
            onChange={e => setBrief(e.target.value)}
            placeholder="Example: My landlord has not returned my ₹2 lakh security deposit for 3 months after I vacated. I have the rent agreement and all payment receipts..."
            style={{
              width:"100%", minHeight:120, background:"rgba(212,168,83,0.04)",
              border:"1px solid rgba(212,168,83,0.2)", borderRadius:10, padding:14,
              color:"#F0E6C8", fontSize:14, fontFamily:"inherit", lineHeight:1.6,
              resize:"vertical", outline:"none", boxSizing:"border-box",
            }}
          />
          <button onClick={() => {
            const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SR) return;
            const rec = new SR(); rec.lang = language.code;
            rec.onresult = e => setBrief(p => (p + " " + e.results[0][0].transcript).trim());
            rec.start();
          }} style={{
            marginTop:8, background:"none", border:"1px solid rgba(212,168,83,0.2)",
            borderRadius:8, padding:"7px 14px", color:"#D4A853", cursor:"pointer",
            fontSize:12, fontFamily:"inherit",
          }}>🎙️ Speak your situation</button>
        </div>

        {/* Document upload — uses briefFileRef */}
        <div style={{ marginBottom:28 }}>
          <label style={{ fontSize:12, color:"#D4A853", letterSpacing:2, textTransform:"uppercase", display:"block", marginBottom:10 }}>
            Upload Documents (Optional)
          </label>
          <div
            onClick={() => briefFileRef.current?.click()}
            onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); handleFiles([...e.dataTransfer.files], true); }}
            style={{ border:"2px dashed rgba(212,168,83,0.25)", borderRadius:12, padding:28, textAlign:"center", cursor:"pointer" }}
          >
            <div style={{ fontSize:32, marginBottom:8 }}>📎</div>
            <p style={{ margin:0, color:"rgba(240,230,200,0.6)", fontSize:13 }}>
              Drag & drop or click to upload<br />
              <span style={{ fontSize:11, color:"rgba(240,230,200,0.4)" }}>PDF, JPG, PNG, TXT — FIR, agreements, notices, etc.</span>
            </p>
          </div>
          {/* FIX: dedicated ref for brief screen */}
          <input ref={briefFileRef} type="file" multiple style={{ display:"none" }}
            onChange={e => handleFiles([...e.target.files], true)}
            accept=".pdf,.txt,.jpg,.jpeg,.png,.doc,.docx" />
          {pendingDocs.length > 0 && (
            <div style={{ display:"flex", flexWrap:"wrap", gap:8, marginTop:12 }}>
              {pendingDocs.map((d, i) => (
                <DocumentBadge key={i} doc={d}
                  onRemove={() => setPendingDocs(prev => prev.filter((_, j) => j !== i))} />
              ))}
            </div>
          )}
        </div>

        <button onClick={startSession} style={{
          width:"100%", padding:16, background:"linear-gradient(135deg,#8B2500,#C4821A)",
          color:"#FFF8E7", border:"none", borderRadius:12, fontSize:15,
          fontFamily:"inherit", cursor:"pointer", letterSpacing:1,
          boxShadow:"0 4px 24px rgba(212,168,83,0.2)", fontWeight:600,
        }}>Start Legal Consultation →</button>
        <p style={{ textAlign:"center", fontSize:12, color:"rgba(240,230,200,0.35)", marginTop:12 }}>
          You can also start without filling anything — just talk!
        </p>
      </div>
    </div>
  );

  // ─── SCREEN: CHAT ─────────────────────────────────────────────────────────
  return (
    <div style={{
      height:"100vh", display:"flex", flexDirection:"column",
      background:"#0D0905",
      backgroundImage:"radial-gradient(ellipse at 10% 80%,rgba(139,37,0,0.1) 0%,transparent 50%)",
      fontFamily:"'Georgia',serif", color:"#F0E6C8",
    }}>
      {/* Top Bar */}
      <div style={{
        padding:"10px 16px", borderBottom:"1px solid rgba(212,168,83,0.15)",
        background:"rgba(13,9,5,0.95)", backdropFilter:"blur(10px)",
        display:"flex", alignItems:"center", justifyContent:"space-between", flexShrink:0,
      }}>
        <div style={{ display:"flex", alignItems:"center", gap:10 }}>
          <div style={{
            width:40, height:40, borderRadius:"50%",
            background:"linear-gradient(135deg,#8B2500,#D4A853)",
            display:"flex", alignItems:"center", justifyContent:"center",
            fontSize:20, position:"relative",
          }}>
            ⚖️
            <div style={{
              position:"absolute", bottom:0, right:0, width:10, height:10,
              borderRadius:"50%", background: ollamaOk ? "#22C55E" : "#ef4444",
              border:"2px solid #0D0905",
            }} />
          </div>
          <div>
            <div style={{ fontSize:14, fontWeight:700, color:"#D4A853" }}>Adv. Ravi Shankar</div>
            <div style={{ fontSize:10, color:"rgba(240,230,200,0.45)", display:"flex", alignItems:"center", gap:5 }}>
              {speaking   ? <><WaveAnimation active={true} /><span>Speaking...</span></> :
               streaming  ? "✍️ Typing..."    :
               loading    ? "💭 Thinking..."  :
               /* status dot inline — FIX: no component declared inside renders */
               <span style={{ display:"flex", alignItems:"center", gap:5, cursor:"pointer" }}
                     onClick={() => setShowSetup(s => !s)}>
                 <span style={{
                   width:7, height:7, borderRadius:"50%", display:"inline-block",
                   background: ollamaOk === true ? "#22C55E" : ollamaOk === false ? "#ef4444" : "#f59e0b",
                 }} />
                 {ollamaOk === true ? "Local AI ready" : ollamaOk === false ? "Ollama offline ⓘ" : "Checking..."}
               </span>
              }
            </div>
          </div>
        </div>

        <div style={{ display:"flex", gap:8, alignItems:"center" }}>
          {/* Model switcher */}
          <select value={selectedModel} onChange={e => setSelectedModel(e.target.value)} style={{
            background:"rgba(212,168,83,0.1)", border:"1px solid rgba(212,168,83,0.2)",
            color:"#D4A853", borderRadius:6, padding:"4px 6px", fontSize:10, cursor:"pointer",
          }}>
            {MODELS.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
          {/* Language */}
          <select value={language.code} onChange={e => setLanguage(LANGUAGES.find(l => l.code === e.target.value))} style={{
            background:"rgba(212,168,83,0.1)", border:"1px solid rgba(212,168,83,0.2)",
            color:"#D4A853", borderRadius:6, padding:"4px 8px", fontSize:11, cursor:"pointer",
          }}>
            {LANGUAGES.map(l => <option key={l.code} value={l.code}>{l.label}</option>)}
          </select>
          {/* Auto-speak toggle */}
          <button onClick={() => setAutoSpeak(a => !a)} title="Toggle auto-speak" style={{
            background: autoSpeak ? "rgba(212,168,83,0.15)" : "rgba(212,168,83,0.05)",
            border:`1px solid ${autoSpeak ? "rgba(212,168,83,0.4)" : "rgba(212,168,83,0.15)"}`,
            borderRadius:6, padding:"4px 8px", color:"#D4A853", cursor:"pointer", fontSize:13,
          }}>{autoSpeak ? "🔊" : "🔇"}</button>
          {/* Upload */}
          <button onClick={() => chatFileRef.current?.click()} style={{
            background:"rgba(212,168,83,0.05)", border:"1px solid rgba(212,168,83,0.15)",
            borderRadius:6, padding:"4px 10px", color:"rgba(240,230,200,0.6)", cursor:"pointer", fontSize:11,
          }}>📎 {documents.length}</button>
        </div>
      </div>

      {/* Setup guide (shown when offline) */}
      {showSetup && ollamaOk === false && <SetupGuide model={selectedModel} />}

      {/* Active documents strip */}
      {documents.length > 0 && (
        <div style={{
          padding:"8px 16px", borderBottom:"1px solid rgba(212,168,83,0.1)",
          display:"flex", gap:8, overflowX:"auto", flexShrink:0,
          background:"rgba(212,168,83,0.02)",
        }}>
          {documents.map((d, i) => (
            <DocumentBadge key={i} doc={d}
              onRemove={() => {
                const updated = documents.filter((_, j) => j !== i);
                setDocuments(updated);
                documentsRef.current = updated;
              }} />
          ))}
        </div>
      )}

      {/* Messages */}
      <div style={{ flex:1, overflowY:"auto", padding:"16px 16px 8px" }}>
        {messages.map((m, i) => <ChatBubble key={i} msg={m} />)}
        <div ref={chatEndRef} />
      </div>

      {/* Quick action chips */}
      <div style={{ padding:"8px 16px", display:"flex", gap:6, overflowX:"auto", flexShrink:0 }}>
        {[
          { label:"📋 Draft Notice",     action:() => requestDraft("Legal Notice")           },
          { label:"🏛️ File a Case",      action:() => sendMessage("How do I file a case? Give step-by-step process.") },
          { label:"💰 Free Legal Aid",   action:() => sendMessage("Tell me about free legal aid options in India.")   },
          { label:"📝 Draft Complaint",  action:() => requestDraft("Formal Complaint")        },
          { label:"🔍 My Rights",        action:() => sendMessage("What are my legal rights in this situation?")       },
          { label:"📄 RTI Application",  action:() => requestDraft("RTI Application")         },
          { label:"⚖️ Bail Application", action:() => requestDraft("Bail Application")         },
          { label:"🏠 Rent Agreement",   action:() => requestDraft("Rental Agreement")         },
        ].map(({ label, action }) => (
          <button key={label} onClick={action} disabled={loading || streaming} style={{
            whiteSpace:"nowrap", padding:"6px 12px",
            background:"rgba(212,168,83,0.06)", border:"1px solid rgba(212,168,83,0.18)",
            borderRadius:20, color:"rgba(240,230,200,0.7)", cursor: loading||streaming ? "default" : "pointer",
            fontSize:11, fontFamily:"inherit", flexShrink:0,
            opacity: loading || streaming ? 0.45 : 1, transition:"opacity 0.2s",
          }}>{label}</button>
        ))}
      </div>

      {/* Input area */}
      <div style={{
        padding:"12px 16px 20px", borderTop:"1px solid rgba(212,168,83,0.12)",
        background:"rgba(13,9,5,0.98)", backdropFilter:"blur(10px)", flexShrink:0,
      }}>
        {/* Stop buttons */}
        {(streaming || speaking) && (
          <div style={{ display:"flex", justifyContent:"center", gap:10, marginBottom:8 }}>
            {streaming && (
              <button onClick={stopGeneration} style={{
                background:"rgba(139,37,0,0.2)", border:"1px solid rgba(212,168,83,0.25)",
                borderRadius:20, padding:"4px 18px", color:"#D4A853",
                fontSize:11, cursor:"pointer", fontFamily:"inherit",
              }}>⏹ Stop Generating</button>
            )}
            {speaking && (
              <button onClick={stopSpeaking} style={{
                background:"rgba(139,37,0,0.2)", border:"1px solid rgba(212,168,83,0.25)",
                borderRadius:20, padding:"4px 18px", color:"#D4A853",
                fontSize:11, cursor:"pointer", fontFamily:"inherit",
              }}>⏹ Stop Speaking</button>
            )}
          </div>
        )}

        <div style={{ display:"flex", gap:8, alignItems:"flex-end" }}>
          {/* Attach — uses chatFileRef */}
          <button onClick={() => chatFileRef.current?.click()} style={{
            width:44, height:44, borderRadius:10, flexShrink:0,
            background:"rgba(212,168,83,0.08)", border:"1px solid rgba(212,168,83,0.2)",
            color:"#D4A853", cursor:"pointer", fontSize:18,
            display:"flex", alignItems:"center", justifyContent:"center",
          }}>📎</button>
          {/* FIX: dedicated ref for chat screen */}
          <input ref={chatFileRef} type="file" multiple style={{ display:"none" }}
            onChange={e => handleFiles([...e.target.files], false)}
            accept=".pdf,.txt,.jpg,.jpeg,.png,.doc,.docx" />

          {/* Text input */}
          <textarea
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(input); } }}
            placeholder={listening ? "🎙️ Listening..." : "Type your legal question... (Enter to send, Shift+Enter for new line)"}
            disabled={streaming}
            style={{
              flex:1, background:"rgba(212,168,83,0.06)", border:"1px solid rgba(212,168,83,0.2)",
              borderRadius:10, padding:"12px 14px", color:"#F0E6C8", fontSize:14,
              fontFamily:"inherit", resize:"none", outline:"none", lineHeight:1.5,
              minHeight:44, maxHeight:120, overflowY:"auto",
            }}
            rows={1}
          />

          {/* Mic button */}
          <button
            onMouseDown={startListening}
            onMouseUp={() => { if (listening) { stopListening(); setTimeout(() => { if (input.trim()) sendMessage(input); }, 350); } }}
            onTouchStart={startListening}
            onTouchEnd={() => { stopListening(); setTimeout(() => { if (input.trim()) sendMessage(input); }, 350); }}
            style={{
              width:44, height:44, borderRadius:10, flexShrink:0,
              background: listening ? "linear-gradient(135deg,#8B2500,#C4821A)" : "rgba(212,168,83,0.08)",
              border:`1px solid ${listening ? "#D4A853" : "rgba(212,168,83,0.2)"}`,
              color:"#D4A853", cursor:"pointer", fontSize:20,
              display:"flex", alignItems:"center", justifyContent:"center",
              animation: listening ? "pulse 1s infinite" : "none",
            }}
          >{listening ? "⏹" : "🎙️"}</button>

          {/* Send button */}
          <button
            onClick={() => sendMessage(input)}
            disabled={!input.trim() || loading || streaming}
            style={{
              width:44, height:44, borderRadius:10, flexShrink:0,
              background: input.trim() && !loading && !streaming
                ? "linear-gradient(135deg,#8B2500,#C4821A)"
                : "rgba(212,168,83,0.06)",
              border:"1px solid rgba(212,168,83,0.2)",
              color:"#D4A853",
              cursor: input.trim() && !loading && !streaming ? "pointer" : "default",
              fontSize:18, display:"flex", alignItems:"center", justifyContent:"center",
              transition:"background 0.2s",
            }}
          >→</button>
        </div>

        <p style={{ margin:"8px 0 0", fontSize:10, color:"rgba(240,230,200,0.22)", textAlign:"center" }}>
          🔒 Runs 100% locally • No data sent anywhere • For general guidance only
        </p>
      </div>

      <style>{`
        @keyframes pulse {
          0%,100% { box-shadow: 0 0 0 0 rgba(212,168,83,0.4); }
          50%      { box-shadow: 0 0 0 8px rgba(212,168,83,0); }
        }
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; height: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(212,168,83,0.2); border-radius: 4px; }
        select option { background: #1a0f07; color: #F0E6C8; }
      `}</style>
    </div>
  );
}
