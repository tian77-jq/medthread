/* MedThread 前端：双语切换 + 工作台 Tab + 对话 + 患者档案 */
"use strict";

const TOKEN = "dev-token-0000";
let lang = (() => { try { return localStorage.getItem("medagent-lang") || "zh"; } catch { return "zh"; } })();
let role = "doctor";
let patientCtx = "";
let sessionId = (() => {
  try {
    let sid = localStorage.getItem("medagent-sid");
    if (!sid) {
      sid = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : ("s-" + Date.now() + "-" + Math.random().toString(16).slice(2));
      localStorage.setItem("medagent-sid", sid);
    }
    return sid;
  } catch { return "web-" + Date.now(); }
})();
let taskId = (() => {
  try { return localStorage.getItem("medagent-task-" + sessionId) || ""; } catch { return ""; }
})();
function saveTaskId(tid) {
  taskId = tid || "";
  try {
    if (taskId) localStorage.setItem("medagent-task-" + sessionId, taskId);
    else localStorage.removeItem("medagent-task-" + sessionId);
  } catch { /* 忽略 */ }
}

const I18N = {
  zh: {
    "brand.sub": "医疗智能体",
    "nav.studio": "工作台", "nav.features": "功能", "nav.research": "研究",
    "nav.pricing": "定价", "nav.contact": "联系", "nav.signin": "开始体验",
    "nav.classic": "经典界面",
    "announce.badge": "新",
    "announce.text": "MedThread：会说人话的医疗健康智能体 · 情绪感知 · 意图理解 · 长期记忆 · 隐私保护",
    "hero.title.a": "健康问题，交给", "hero.title.b": "MedThread。",
    "hero.sub": "头疼脑热、用药疑问、报告上的箭头看不懂……直接问。代码先读懂你的情绪，模型再判断你想问什么，用你当下需要的方式讲清楚。你说过的过敏、用药和偏好会形成长期记忆，患者档案按角色脱敏，越权自动拦截。",
    "hero.cta1": "开始问答", "hero.cta2": "接入 API",
    "tab.qa": "健康问答", "tab.records": "患者档案",
    "studio.note": "情绪感知 · 隐私脱敏 · 越权拦截 · 检查点恢复",
    "qa.prompts": "常见问题",
    "qa.p1": "最近总是头晕乏力是怎么回事？", "qa.p2": "我有点担心，阿司匹林和华法林能一起吃吗？",
    "qa.p3": "体检报告上血脂偏高要注意什么？", "qa.p4": "帮我看看患者 P001 的档案",
    "qa.hint": "也可以直接在输入框里提问",
    "qa.placeholder": "说说哪里不舒服，或者想了解什么健康问题…",
    "qa.send": "发送",
    "ctx.role": "身份", "ctx.patient": "患者", "ctx.patient.none": "（未指定）",
    "ctx.tone": "口吻", "ctx.tone.title": "模型回答的口吻（代码识别情绪，模型据此调整措辞）",
    "tone.warm": "温暖体贴", "tone.plain": "通俗大白话", "tone.concise": "专业简洁", "tone.formal": "严谨书面",
    "role.doctor": "医生", "role.nurse": "护士", "role.family": "家属", "role.patient": "患者本人",
    "disclaimer": "回答由 AI 根据医学常识生成，仅供健康参考，不能替代医生面诊；急症请立即拨打当地急救电话（香港 999 / 内地 120）。",
        "features.title": "为什么选择 MedThread",
    "features.f1.t": "隐私脱敏", "features.f1.d": "姓名、电话、身份证号等身份字段自动打码，临床信息按角色放行。",
    "features.f2.t": "越权拦截", "features.f2.d": "患者只能查看自己的档案，越权访问返回 403，不泄露任何字段。",
    "features.f3.t": "会说人话", "features.f3.d": "模型先判断你想问什么（用药、症状、报告解读…），再结合你此刻的情绪与所选口吻回答；自伤、过量等危险信号由代码安全底线拦截。",
    "features.f4.t": "分层记忆", "features.f4.d": "工作记忆记住当前任务，长期记忆沉淀你说过的过敏、用药与偏好，任务检查点可恢复；时间线按事件发生日期排序，冲突与用药安全由代码兜底，记忆按患者或会话隔离、可查看可清除。",
    "research.title": "技术底座",
    "research.sub": "通义千问 qwen-flash 一次调用完成意图识别与作答；代码层负责情绪识别与落库、任务工作记忆与检查点、长期记忆、时间化时间线、隐私脱敏、患者档案 RBAC 越权拦截与安全红线兜底。记忆不额外调用模型，不跨患者混用。",
    "pricing.title": "简单定价",
    "pricing.p1.t": "个人试用", "pricing.p1.d": "本地部署，接入通义千问等通用大模型，开放全部问答能力。",
    "pricing.p2.t": "医院内网", "pricing.p2.d": "医院内网部署，接入患者档案，多角色权限、情绪状态留痕与审计日志。",
    "pricing.p3.t": "企业集成", "pricing.p3.d": "对外 API / 多角色权限与审计日志，支持机构把 MedThread 接入自有系统。",
    "footer.note": "本演示中的回答由 AI 生成，仅供健康参考，不构成医疗建议；急症请立即拨打当地急救电话（香港 999 / 内地 120）。",
    "status.connecting": "连接中…", "status.ready": "模型已就绪 · {m}",
    "status.nomodel": "模型未配置（兜底模式）", "status.offline": "服务未连接",
    "chat.greeting": "你好，我是 MedThread。哪里不舒服、用药有疑问、报告看不懂，都可以直接问我。",
    "records.loading": "加载患者档案…", "records.empty": "暂无患者档案",
    "records.no_access": "无权限查看患者档案", "records.error": "患者档案加载失败",
    "rec.name": "姓名", "rec.idcard": "身份证号", "rec.phone": "电话",
    "rec.mrn": "病历号", "rec.diagnosis": "诊断", "rec.allergies": "过敏史",
    "src.title": "参考来源",
    "memory.title": "长期记忆", "memory.empty": "暂无长期记忆。试试说“我对青霉素过敏，正在吃阿司匹林，我喜欢简短回答”。",
    "memory.hint": "来自你在对话中的自述，可随时清除",
    "memory.clear": "清除长期记忆", "memory.cleared": "已清除",
    "memory.scope.patient": "患者", "memory.scope.session": "本会话",
    "state.title": "任务状态 · 工作记忆 · 检查点", "state.empty": "发一句话后，这里会出现任务 ID、工作记忆与检查点；同一任务会自动承接上次进度。",
    "handoff.generate": "生成就医摘要", "handoff.copy": "复制摘要",
    "handoff.hint": "整理机构档案 + 患者自述，供医护交接参考；不调用模型。",
    "handoff.copied": "已复制", "handoff.need_patient": "请先在上方选择患者",
    "handoff.loading": "正在整理…", "handoff.error": "就医摘要生成失败",
    "timeline.title": "时间化患者记忆（按发生日期）", "timeline.need_patient": "请先在上方选择患者，再按日期记录事件或生成交付文档。",
    "timeline.date_title": "发生/文档日期（可留空）",
    "timeline.placeholder": "例如：2026-12-24 复查血压128/82，无头晕，停用阿司匹林",
    "timeline.add": "记录事件", "timeline.adding": "记录中…", "timeline.empty": "暂无时间线事件。可以在对话框中自述（如“2026-12-10 血压150/95，头晕”），或在上面手动记录。",
    "timeline.latest": "最新状态", "timeline.conflict": "需核实", "timeline.saved": "已记入时间线", "timeline.exists": "该事件已存在，未重复记录",
    "timeline.delete": "删除", "timeline.del_confirm": "删除这条时间线事件？",
    "docs.label": "交付文档（代码生成）", "doc.preview": "预览", "doc.need_patient": "请先选择患者",
    "doc.handoff_summary": "就医摘要", "doc.referral_letter": "转诊信", "doc.medication_list": "用药清单", "doc.followup_plan": "复诊计划",
    "doc.generating": "正在生成…", "doc.error": "文档生成失败",
    "trace.title": "智能体工具编排", "trace.done": "完成", "trace.error": "失败", "trace.deliverable": "已准备交付文档",
    "trace.requires_patient": "识别到交付文档需求，请先选择患者后再生成。"
  },
  en: {
    "brand.sub": "Medical Agent",
    "nav.studio": "Studio", "nav.features": "Features", "nav.research": "Research",
    "nav.pricing": "Pricing", "nav.contact": "Contact", "nav.signin": "Get started",
    "nav.classic": "Classic",
    "announce.badge": "New",
    "announce.text": "MedThread: a medical assistant that talks like a human — emotion-aware, intent-aware, long-term memory, privacy-first.",
    "hero.title.a": "Every health question, answered", "hero.title.b": "with care.",
    "hero.sub": "Headaches, medication questions, lab results you can't decode — just ask. Code reads your emotion first, the model figures out what you need and answers in the way that fits you. Allergies, medications and preferences you mention become long-term memory; patient records are masked by role with automatic access control.",
    "hero.cta1": "Start asking", "hero.cta2": "Get API",
    "tab.qa": "Health Q&A", "tab.records": "Patient records",
    "studio.note": "Emotion-aware · Masked · Access-controlled · Resumable",
    "qa.prompts": "Common questions",
    "qa.p1": "I keep feeling dizzy and tired — what could it be?", "qa.p2": "I'm a bit worried: can aspirin be taken with warfarin?",
    "qa.p3": "My checkup shows high blood lipids — what should I watch?", "qa.p4": "Show patient P001's record",
    "qa.hint": "Or just type your question in the box",
    "qa.placeholder": "Tell me what you're feeling, or ask any health question…",
    "qa.send": "Send",
    "ctx.role": "Role", "ctx.patient": "Patient", "ctx.patient.none": "(not selected)",
    "ctx.tone": "Tone", "ctx.tone.title": "Answer tone (code detects emotion; the model adjusts wording)",
    "tone.warm": "Warm", "tone.plain": "Plain language", "tone.concise": "Concise", "tone.formal": "Formal",
    "role.doctor": "Doctor", "role.nurse": "Nurse", "role.family": "Family", "role.patient": "Patient",
    "disclaimer": "Answers are AI-generated for general health reference only and cannot replace a doctor's diagnosis; call 999 in Hong Kong or 120 in mainland China in an emergency.",
        "features.title": "Why MedThread",
    "features.f1.t": "Privacy masking", "features.f1.d": "Name, phone and ID number are masked automatically; clinical fields are released by role.",
    "features.f2.t": "Access control", "features.f2.d": "Patients can only view their own records; unauthorized access returns 403 with no data leaked.",
    "features.f3.t": "Talks like a human", "features.f3.d": "The model identifies what you need (medication, symptoms, reports…) and answers in your chosen tone based on your emotion; code blocks self-harm / overdose red lines.",
    "features.f4.t": "Layered memory", "features.f4.d": "Working memory tracks the current task, long-term memory stores allergies, medications and preferences, and checkpoints make tasks resumable. Code builds an event-date timeline, flags record conflicts and medication risks, and keeps memory isolated per patient or session.",
    "research.title": "Under the hood",
    "research.sub": "Qwen-Flash identifies intent and answers in a single call; code handles emotion detection and persistence, task working memory and checkpoints, long-term memory, a dated timeline, privacy masking, RBAC for patient records, and safety red lines. Memory uses no extra model calls and never mixes patients.",
    "pricing.title": "Simple pricing",
    "pricing.p1.t": "Personal", "pricing.p1.d": "Local deployment with any OpenAI-compatible model such as Qwen — full Q&A.",
    "pricing.p2.t": "Hospital intranet", "pricing.p2.d": "On-premise with patient records, multi-role access, emotion state logs and audit trails.",
    "pricing.p3.t": "Enterprise", "pricing.p3.d": "Public API, multi-role access control and audit logs for integrating MedThread into your own systems.",
    "footer.note": "Answers in this demo are AI-generated for general health reference only; not medical advice. Call 999 in Hong Kong or 120 in mainland China in an emergency.",
    "status.connecting": "Connecting…", "status.ready": "Model ready · {m}",
    "status.nomodel": "Model not configured (fallback mode)", "status.offline": "Service offline",
    "chat.greeting": "Hi, I'm MedThread. Tell me how you feel, ask about medicines, or let's make sense of your lab results.",
    "records.loading": "Loading records…", "records.empty": "No patient records",
    "records.no_access": "No access to patient records", "records.error": "Failed to load records",
    "rec.name": "Name", "rec.idcard": "ID number", "rec.phone": "Phone",
    "rec.mrn": "MRN", "rec.diagnosis": "Diagnosis", "rec.allergies": "Allergies",
    "src.title": "Sources",
    "memory.title": "Long-term memory", "memory.empty": "No long-term memory yet. Try: “I am allergic to penicillin and taking aspirin.”",
    "memory.hint": "Self-reported in this chat; you can clear it anytime",
    "memory.clear": "Clear memory", "memory.cleared": "Cleared",
    "memory.scope.patient": "patient", "memory.scope.session": "this session",
    "state.title": "Task state · Working memory · Checkpoints", "state.empty": "After your first message, the task ID, working memory and checkpoints appear here; the same task resumes from its latest checkpoint.",
    "handoff.generate": "Generate handoff summary", "handoff.copy": "Copy summary",
    "handoff.hint": "Combines the record and self-reported memory for clinician handoff; no model call.",
    "handoff.copied": "Copied", "handoff.need_patient": "Select a patient first",
    "handoff.loading": "Preparing…", "handoff.error": "Failed to generate summary",
    "timeline.title": "Timeline memory (by event date)", "timeline.need_patient": "Select a patient above to record dated events or generate documents.",
    "timeline.date_title": "Event/document date (optional)",
    "timeline.placeholder": "e.g. 2026-12-24 review: BP 128/82, no dizziness, stopped aspirin",
    "timeline.add": "Add event", "timeline.adding": "Saving…", "timeline.empty": "No timeline events yet. Mention a dated event in chat (e.g. “2026-12-10 BP 150/95, dizzy”) or add one above.",
    "timeline.latest": "Latest state", "timeline.conflict": "Needs verification", "timeline.saved": "Added to timeline", "timeline.exists": "Event already exists — not duplicated",
    "timeline.delete": "Delete", "timeline.del_confirm": "Delete this timeline event?",
    "docs.label": "Deliverable documents (generated by code)", "doc.preview": "Preview", "doc.need_patient": "Select a patient first",
    "doc.handoff_summary": "Handoff summary", "doc.referral_letter": "Referral letter", "doc.medication_list": "Medication list", "doc.followup_plan": "Follow-up plan",
    "doc.generating": "Generating…", "doc.error": "Failed to generate document",
    "trace.title": "Agent tool workflow", "trace.done": "done", "trace.error": "error", "trace.deliverable": "Deliverable ready",
    "trace.requires_patient": "Document requested — please select a patient first."
  }
};

const $ = (id) => document.getElementById(id);

let statusState = { kind: "connecting", model: "" };

function t(key) {
  return (I18N[lang] && I18N[lang][key]) || I18N.zh[key] || key;
}

function renderStatus() {
  const st = $("status");
  if (!st) return;
  const kind = statusState.kind;
  if (kind === "ready") {
    st.textContent = t("status.ready").replace("{m}", statusState.model || "");
    st.classList.remove("offline");
  } else if (kind === "nomodel") {
    st.textContent = t("status.nomodel");
    st.classList.add("offline");
  } else if (kind === "offline") {
    st.textContent = t("status.offline");
    st.classList.add("offline");
  } else {
    st.textContent = t("status.connecting");
    st.classList.remove("offline");
  }
}

function applyLang() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (I18N[lang] && I18N[lang][k] != null) el.textContent = I18N[lang][k];
  });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => {
    const k = el.getAttribute("data-i18n-ph");
    if (I18N[lang] && I18N[lang][k]) el.setAttribute("placeholder", I18N[lang][k]);
  });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const k = el.getAttribute("data-i18n-title");
    if (I18N[lang] && I18N[lang][k]) el.setAttribute("title", I18N[lang][k]);
  });
  document.querySelectorAll(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));
  document.title = lang === "zh" ? "MedThread · 医疗智能体" : "MedThread · Medical Agent";
  const sendBtn = $("send");
  if (sendBtn) sendBtn.textContent = t("qa.send");
  renderStatus();
  renderRecords();
  if ($("memory-box")) loadMemory();
  if ($("state-box")) loadMemoryState();
  if ($("timeline-box")) loadTimeline();
}

document.querySelectorAll(".lang-btn").forEach((b) => {
  b.addEventListener("click", () => {
    lang = b.dataset.lang;
    try { localStorage.setItem("medagent-lang", lang); } catch { /* 忽略 */ }
    applyLang();
  });
});

/* ---------------- Tab ---------------- */
function switchTab(name) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  ["qa", "records"].forEach((k) => { $("panel-" + k).hidden = k !== name; });
  if (name === "records") renderRecords();
}
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

/* ---------------- API ---------------- */
function authHeaders(extra) {
  return Object.assign({
    "Authorization": "Bearer " + TOKEN,
    "X-Role": role,
    "X-Patient-Id": patientCtx || "",
  }, extra || {});
}

async function callApi(path, opts = {}) {
  const headers = authHeaders();
  if (opts.body) headers["Content-Type"] = "application/json";
  const res = await fetch(path, {
    method: opts.method || (opts.body ? "POST" : "GET"),
    headers,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    let msg;
    if (d && typeof d === "object") msg = (d.code || "ERROR") + (d.reason ? ": " + d.reason : "") + ". " + (d.message || "");
    else msg = typeof d === "string" ? d : ("HTTP " + res.status);
    throw new Error(msg);
  }
  return data;
}

/* ---------------- 对话 ---------------- */
function docLabel(docType) {
  const k = "doc." + docType;
  const v = t(k);
  return v === k ? docType : v;
}

function addMsg(text, kind, sources, meta, extra) {
  const chat = $("chat");
  const wrap = document.createElement("div");
  wrap.className = "msg " + kind;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrap.appendChild(bubble);
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = meta;
    wrap.appendChild(m);
  }

  const dv = extra && extra.deliverable;
  if (dv && dv.doc_type) {
    const box = document.createElement("div");
    box.className = "deliverable-box";
    if (dv.requires_patient) {
      box.textContent = t("trace.requires_patient");
    } else {
      const label = document.createElement("span");
      label.className = "deliverable-label";
      label.textContent = t("trace.deliverable") + " · " + docLabel(dv.doc_type);
      box.appendChild(label);
      [["html", t("doc.preview")], ["docx", "Word"]].forEach(([fmt, txt]) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "deliverable-btn";
        b.textContent = txt;
        b.addEventListener("click", () => openDoc(dv.doc_type, fmt, dv.formats && dv.formats[fmt]));
        box.appendChild(b);
      });
    }
    wrap.appendChild(box);
  }

  const trace = extra && extra.trace;
  if (trace && trace.length) {
    const det = document.createElement("details");
    det.className = "trace";
    det.open = true;
    const sum = document.createElement("summary");
    sum.textContent = t("trace.title") + " (" + trace.length + ")";
    det.appendChild(sum);
    const ol = document.createElement("ol");
    trace.forEach((st) => {
      const li = document.createElement("li");
      li.className = st.status === "ok" ? "ok" : "bad";
      const ms = Number(st.duration_ms || 0).toFixed(1);
      li.textContent = (st.title || st.tool) + " · " + (st.status === "ok" ? t("trace.done") : t("trace.error"))
        + " · " + ms + " ms" + (st.output_summary ? " — " + st.output_summary : "");
      ol.appendChild(li);
    });
    det.appendChild(ol);
    wrap.appendChild(det);
  }

  if (sources && sources.length) {
    const det = document.createElement("details");
    det.className = "src";
    const sum = document.createElement("summary");
    sum.textContent = t("src.title") + " (" + sources.length + ")";
    det.appendChild(sum);
    const ul = document.createElement("ul");
    sources.forEach((s) => {
      const li = document.createElement("li");
      if (s.type === "patient_record") {
        li.textContent = (lang === "zh" ? "患者档案" : "Patient record") + " " + s.patient_id + " (" + (lang === "zh" ? "可见字段" : "visible fields") + " " + (s.fields || []).length + ", " + (lang === "zh" ? "角色" : "role") + " " + s.rbac_role + ")";
      } else if (s.type === "safety_policy") {
        li.textContent = (lang === "zh" ? "安全边界策略" : "Safety policy") + ": " + s.name;
      } else if (s.type === "model_knowledge") {
        li.className = "warn";
        li.textContent = (lang === "zh" ? "通用医学知识（AI 生成）" : "General medical knowledge (AI-generated)")
          + (s.model ? " · " + s.model : "") + (s.note ? " — " + s.note : "");
      } else if (s.type === "general_knowledge") {
        li.className = "warn";
        li.textContent = (lang === "zh" ? "通用健康参考" : "General health info") + (s.note ? " — " + s.note : "");
      } else if (s.type === "long_term_memory") {
        li.textContent = lang === "zh" ? "长期记忆（用户自述，未由医护核实）" : "Long-term memory (self-reported, not clinically verified)";
      } else if (s.type === "session_summary") {
        li.textContent = lang === "zh" ? "会话摘要（较早轮次压缩）" : "Session summary (earlier turns compressed)";
      } else if (s.type === "patient_timeline") {
        const r = s.date_range || {};
        li.textContent = (lang === "zh" ? "时间化患者记忆（按事件日期排序）" : "Timeline memory (by event date)")
          + " · " + (s.events || 0) + (lang === "zh" ? " 条" : " events")
          + (r.start ? ` · ${r.start} → ${r.end}` : "");
      } else if (s.type === "medication_check") {
        li.textContent = (lang === "zh" ? "用药安全核对（药典）" : "Medication safety check") + " · " + (s.alerts || 0) + (lang === "zh" ? " 条提示" : " alerts");
      } else if (s.type === "deliverable_document") {
        li.textContent = s.name || (lang === "zh" ? "端到端交付文档" : "Deliverable document");
      } else {
        li.textContent = JSON.stringify(s);
      }
      ul.appendChild(li);
    });
    det.appendChild(ul);
    wrap.appendChild(det);
  }
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
}

async function send() {
  const el = $("input");
  const text = el.value.trim();
  if (!text) return;
  el.value = "";
  el.style.height = "auto";
  addMsg(text, "user");

  const btn = $("send");
  btn.disabled = true;
  btn.textContent = "…";
  try {
    const payload = { question: text, session_id: sessionId };
    if (taskId) payload.task_id = taskId;
    let pid = patientCtx;
    if (!pid) {
      const m = text.match(/\bP\d{3}\b/i);
      if (m) {
        pid = m[0].toUpperCase();
        patientCtx = pid;
        const sel = $("patient-sel");
        if (sel && Array.from(sel.options).some((o) => o.value === pid)) sel.value = pid;
      }
    }
    if (pid) payload.patient_id = pid;
    const toneEl = $("tone");
    if (toneEl) payload.tone = toneEl.value;
    let d;
    try {
      d = await callApi("/api/v1/chat", { method: "POST", body: payload });
    } catch (err) {
      // 服务端数据库重置后旧 task_id 可能失效：清掉本地 task_id 自动新建任务并重试一次
      if (payload.task_id && /TASK_NOT_FOUND|TASK_SESSION_MISMATCH|TASK_PATIENT_MISMATCH|TASK_ACCESS/i.test(String(err.message || err))) {
        saveTaskId("");
        delete payload.task_id;
        d = await callApi("/api/v1/chat", { method: "POST", body: payload });
      } else { throw err; }
    }
    if (d.task_id) saveTaskId(d.task_id);
    const st = d.user_state;
    const iz = d.intent_zh || "";
    let meta = "";
    if (st) meta = (lang === "zh"
      ? `意图：${iz || "—"} · 感知状态：${st.emotion_zh} · 口吻：${st.tone_zh}`
      : `intent: ${d.intent || "—"} · state: ${st.emotion} · tone: ${st.tone}`);
    const mem = d.memory || {};
    const saved = Array.isArray(mem.saved) ? mem.saved : [];
    if (saved.length) {
      const learned = saved.map((x) => `${x.type}「${x.value}」`).join("、");
      meta += lang === "zh" ? ` · 已记住：${learned}` : ` · remembered: ${learned}`;
    } else if (mem.long_term_used) {
      meta += lang === "zh" ? ` · 长期记忆：${mem.long_term_used} 条` : ` · long-term memory: ${mem.long_term_used}`;
    }
    if (mem.session_summary_used) meta += lang === "zh" ? " · 已参考会话摘要" : " · summary used";
    const evSaved = Array.isArray(mem.events_saved) ? mem.events_saved : [];
    if (evSaved.length) {
      const dates = evSaved.map((x) => x.event_date).join("、");
      meta += lang === "zh" ? ` · 已记入时间线：${dates}` : ` · timeline event: ${dates}`;
    }
    if (d.timeline_used) meta += lang === "zh" ? ` · 时间线 ${d.timeline_used} 条` : ` · timeline ${d.timeline_used}`;
    if (d.task_id) {
      const ck = d.checkpoint || {};
      meta += lang === "zh"
        ? ` · 任务 ${String(d.task_id).slice(-6)} · 第 ${ck.step || "—"} 步`
        : ` · task ${String(d.task_id).slice(-6)} · ${ck.step || "—"}`;
    }
    if (d.resumed_from) meta += lang === "zh" ? " · 已承接检查点" : " · resumed from checkpoint";
    if (d.latency_ms != null && d.latency_ms > 0) {
      const sec = (Number(d.latency_ms) / 1000).toFixed(1);
      meta += lang === "zh" ? ` · 响应 ${sec}s` : ` · ${sec}s`;
    }
    if (d.model_unavailable) meta += (lang === "zh" ? " · 模型暂时没连上，先给备用回答" : " · model offline, fallback answer");
    addMsg(d.answer, "agent", d.sources, meta, { trace: d.workflow_trace, deliverable: d.deliverable });
    loadMemory();
    loadTimeline();
    loadMemoryState();
  } catch (e) {
    addMsg(String(e.message || e), "err");
  } finally {
    btn.disabled = false;
    btn.textContent = t("qa.send");
  }
}

$("send").addEventListener("click", send);
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
$("input").addEventListener("input", (e) => {
  e.target.style.height = "auto";
  e.target.style.height = Math.min(130, e.target.scrollHeight) + "px";
});

document.querySelectorAll(".prompt").forEach((b) => {
  b.addEventListener("click", () => {
    $("input").value = b.dataset.q;
    send();
  });
});

/* ---------------- 长期记忆（患者或会话作用域） ---------------- */
function memoryQuery() {
  const p = new URLSearchParams();
  p.set("session_id", sessionId);
  if (patientCtx) p.set("patient_id", patientCtx);
  return p.toString();
}

async function loadMemory() {
  const box = $("memory-box");
  const list = $("memory-list");
  const count = $("memory-count");
  if (!box || !list || !count) return;
  try {
    const d = await callApi("/api/v1/memory?" + memoryQuery());
    const items = d.items || [];
    const scope = d.scope === "patient"
      ? (lang === "zh" ? `范围：患者 ${d.patient_id}` : `scope: patient ${d.patient_id}`)
      : (lang === "zh" ? "范围：本会话（匿名）" : "scope: this session");
    count.textContent = (lang === "zh" ? `${items.length} 条` : `${items.length} items`) + " · " + scope;
    list.innerHTML = "";
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "memory-empty";
      empty.textContent = t("memory.empty");
      list.appendChild(empty);
    } else {
      items.forEach((x) => {
        const chip = document.createElement("span");
        chip.className = "memory-chip";
        chip.textContent = `${x.type}：${x.value}`;
        list.appendChild(chip);
      });
    }
    const clearBtn = $("memory-clear");
    if (clearBtn) clearBtn.disabled = !items.length;
    box.dataset.scope = d.scope || "session";
  } catch (e) {
    count.textContent = "—";
    list.innerHTML = "";
    const err = document.createElement("div");
    err.className = "memory-empty";
    err.textContent = String(e.message || e);
    list.appendChild(err);
  }
}

/* ---------------- v1.0：任务 / 工作记忆 / 检查点面板 ---------------- */
function _chip(text, cls) {
  const el = document.createElement("span");
  el.className = "memory-chip" + (cls ? " " + cls : "");
  el.textContent = text;
  return el;
}

async function loadMemoryState() {
  const box = $("state-box");
  const count = $("state-count");
  const sum = $("state-summary");
  const wmEl = $("state-wm");
  const cpEl = $("state-checkpoints");
  if (!box || !count || !sum || !wmEl || !cpEl) return;
  try {
    const d = await callApi("/api/v1/sessions/" + encodeURIComponent(sessionId) + "/memory-state?include_stopped=true");
    const task = d.task || null;
    const wm = (d.working_memory && d.working_memory.state) || null;
    const cps = d.checkpoints || [];
    const lt = d.long_term || {};
    sum.innerHTML = "";
    wmEl.innerHTML = "";
    cpEl.innerHTML = "";
    if (!task && !wm) {
      count.textContent = "—";
      sum.textContent = t("state.empty");
      return;
    }
    if (task && task.task_id) saveTaskId(task.task_id);
    count.textContent = (lang === "zh" ? "已保存" : "saved")
      + (d.working_memory ? ` · v${d.working_memory.version || 1}` : "")
      + ` · ${cps.length} ${lang === "zh" ? "个检查点" : "checkpoints"}`;
    const head = document.createElement("div");
    head.className = "tl-latest";
    const bits = [];
    if (task) bits.push(`${lang === "zh" ? "任务" : "task"} ${task.task_id} · ${task.status || "active"}`);
    if (d.latest_checkpoint) bits.push(`${lang === "zh" ? "最新检查点" : "latest"} ${d.latest_checkpoint.step || "—"}（${d.latest_checkpoint.label || ""}）`);
    if (d.working_memory) bits.push(`${lang === "zh" ? "工作记忆版本" : "WM version"} v${d.working_memory.version || 1}`);
    head.textContent = bits.join(" · ");
    sum.appendChild(head);

    if (wm) {
      const prof = wm.profile_snapshot || {};
      const ctx = wm.context || {};
      const add = (label, val) => {
        if (val == null || val === "" || (Array.isArray(val) && !val.length)) return;
        wmEl.appendChild(_chip(label + "：" + (Array.isArray(val) ? val.join("、") : val), "wm-chip"));
      };
      add(lang === "zh" ? "任务目标" : "goal", wm.task_goal);
      add(lang === "zh" ? "最近问题" : "last question", wm.last_question);
      add(lang === "zh" ? "上一轮意图" : "last intent", wm.last_intent);
      add(lang === "zh" ? "情绪" : "emotion", (wm.user_state || {}).emotion_zh || (wm.user_state || {}).emotion);
      add(lang === "zh" ? "年龄" : "age", prof.age_years);
      add(lang === "zh" ? "过敏" : "allergies", prof.allergies);
      add(lang === "zh" ? "当前用药" : "active meds", prof.active_medications);
      add(lang === "zh" ? "已停用" : "stopped meds", prof.stopped_medications);
      add(lang === "zh" ? "慢病/情况" : "conditions", prof.conditions);
      add(lang === "zh" ? "偏好" : "preferences", prof.preferences);
      add(lang === "zh" ? "健康目标" : "goals", prof.goals);
      add(lang === "zh" ? "近期症状" : "symptoms", prof.recent_symptoms);
      add(lang === "zh" ? "待办" : "awaiting", wm.awaiting);
      if (wm.deliverable) add(lang === "zh" ? "交付物" : "deliverable", wm.deliverable.title || wm.deliverable.doc_type);
      if (ctx.timeline_events) add(lang === "zh" ? "时间线" : "timeline", `${ctx.timeline_events} ${lang === "zh" ? "条" : "events"}`);
      add(lang === "zh" ? "最新事件日期" : "latest event", ctx.latest_event_date);
      if (ctx.risk_emergency) add(lang === "zh" ? "风险" : "risk", lang === "zh" ? "已触发急诊提醒" : "emergency alert");
      if (ctx.medication_alerts) add(lang === "zh" ? "用药提醒" : "med alerts", ctx.medication_alerts);
      if (wm.resumed_from) add(lang === "zh" ? "承接检查点" : "resumed from", String(wm.resumed_from).slice(-8));
      if (wm.user_state && wm.user_state.turns) add(lang === "zh" ? "轮次" : "turns", wm.user_state.turns);
    }
    if (cps.length) {
      const title = document.createElement("div");
      title.className = "tl-meta";
      title.textContent = lang === "zh" ? "检查点历史（可按 task_id 恢复）" : "Checkpoints (resume by task_id)";
      cpEl.appendChild(title);
      cps.slice(0, 6).forEach((c) => {
        const row = document.createElement("div");
        row.className = "tl-item";
        const dt = document.createElement("span");
        dt.className = "tl-date";
        dt.textContent = String(c.created_at || "").slice(11, 19);
        const body = document.createElement("div");
        body.className = "tl-body";
        const strong = document.createElement("strong");
        strong.textContent = `${c.step || "—"} · ${c.label || ""}`;
        body.appendChild(strong);
        row.append(dt, body);
        cpEl.appendChild(row);
      });
    }
    const ltMeta = document.createElement("div");
    ltMeta.className = "tl-meta";
    ltMeta.textContent = (lang === "zh"
      ? `长期记忆：当前 ${lt.active_count || 0} 条 · 已停用 ${lt.stopped_count || 0} 条`
      : `Long-term memory: ${lt.active_count || 0} active · ${lt.stopped_count || 0} stopped`);
    wmEl.appendChild(ltMeta);
  } catch (e) {
    count.textContent = "—";
    sum.textContent = String(e.message || e);
    wmEl.innerHTML = "";
    cpEl.innerHTML = "";
  }
}

async function clearMemory() {
  const msg = lang === "zh"
    ? "确定清除当前范围的长期记忆吗？此操作不可恢复。"
    : "Clear long-term memory for the current scope? This cannot be undone.";
  if (!window.confirm(msg)) return;
  try {
    await callApi("/api/v1/memory?" + memoryQuery(), { method: "DELETE" });
    await loadMemory();
    const box = $("memory-box");
    if (box) box.open = true;
  } catch (e) {
    const list = $("memory-list");
    if (list) {
      list.innerHTML = "";
      const err = document.createElement("div");
      err.className = "memory-empty";
      err.textContent = String(e.message || e);
      list.appendChild(err);
    }
  }
}

if ($("memory-clear")) $("memory-clear").addEventListener("click", clearMemory);

/* ---------------- 时间化患者记忆：事件、时间线、交付文档 ---------------- */
async function loadTimeline() {
  const count = $("timeline-count");
  const sum = $("timeline-summary");
  const list = $("timeline-list");
  const addBtn = $("event-add");
  const input = $("event-input");
  const dateEl = $("event-date");
  if (!count || !sum || !list) return;
  const usable = !!patientCtx;
  if (addBtn) addBtn.disabled = !usable;
  if (input) input.disabled = !usable;
  if (dateEl) dateEl.disabled = !usable;
  document.querySelectorAll(".doc-item button").forEach((b) => { b.disabled = !usable; });
  if (!usable) {
    count.textContent = "—";
    sum.textContent = t("timeline.need_patient");
    list.innerHTML = "";
    return;
  }
  try {
    const d = await callApi("/api/v1/patients/" + encodeURIComponent(patientCtx) + "/timeline");
    const total = d.total || 0;
    const dr = d.date_range || {};
    count.textContent = (lang === "zh" ? `${total} 条` : `${total} events`)
      + (dr.start ? ` · ${dr.start} → ${dr.end}` : "");
    list.innerHTML = "";
    sum.innerHTML = "";
    if (!total) {
      sum.textContent = t("timeline.empty");
      return;
    }
    const head = document.createElement("div");
    head.className = "tl-latest";
    const strong = document.createElement("strong");
    strong.textContent = t("timeline.latest") + "：";
    head.appendChild(strong);
    head.appendChild(document.createTextNode(d.latest_summary || ""));
    sum.appendChild(head);
    (d.conflicts || []).forEach((c) => {
      const chip = document.createElement("div");
      chip.className = "tl-conflict";
      chip.textContent = "⚠ " + t("timeline.conflict") + "：" + c;
      sum.appendChild(chip);
    });
    const srcMap = { chat: "自述/对话", document: "上传文档", manual: "手动记录", clinic: "机构记录" };
    (d.events || []).forEach((e) => {
      const item = document.createElement("div");
      item.className = "tl-item";
      const dt = document.createElement("span");
      dt.className = "tl-date";
      dt.textContent = e.event_date || "—";
      const body = document.createElement("div");
      body.className = "tl-body";
      const title = document.createElement("strong");
      title.textContent = e.title || e.event_type || "";
      body.appendChild(title);
      const content = document.createElement("div");
      content.className = "tl-content";
      content.textContent = e.content || "";
      body.appendChild(content);
      const meta = document.createElement("span");
      meta.className = "tl-meta";
      const src = lang === "zh" ? (srcMap[e.source_type] || e.source_type || "记录") : (e.source_type || "record");
      meta.textContent = src + (e.source_ref ? " · " + e.source_ref : "")
        + (e.date_source === "relative" ? (lang === "zh" ? " · 相对日期" : " · relative date") : "");
      body.appendChild(meta);
      const del = document.createElement("button");
      del.type = "button";
      del.className = "tl-del";
      del.textContent = "×";
      del.title = t("timeline.delete");
      del.addEventListener("click", () => deleteEvent(e.id));
      item.append(dt, body, del);
      list.appendChild(item);
    });
    list.scrollTop = list.scrollHeight;
  } catch (e) {
    count.textContent = "—";
    sum.textContent = String(e.message || e);
    list.innerHTML = "";
  }
}

async function deleteEvent(id) {
  if (!patientCtx) return;
  if (!window.confirm(t("timeline.del_confirm"))) return;
  try {
    await callApi("/api/v1/patients/" + encodeURIComponent(patientCtx) + "/events/" + id, { method: "DELETE" });
    await loadTimeline();
    loadMemory();
  } catch (e) {
    alert(String(e.message || e));
  }
}

async function addEvent() {
  if (!patientCtx) { alert(t("doc.need_patient")); return; }
  const input = $("event-input");
  const dateEl = $("event-date");
  const btn = $("event-add");
  const text = (input && input.value || "").trim();
  if (!text) return;
  const body = { text };
  if (dateEl && dateEl.value) body.event_date = dateEl.value;
  if (btn) { btn.disabled = true; btn.textContent = t("timeline.adding"); }
  try {
    const d = await callApi("/api/v1/patients/" + encodeURIComponent(patientCtx) + "/events", { method: "POST", body });
    if (input) input.value = "";
    if (dateEl) dateEl.value = "";
    await loadTimeline();
    const sum = $("timeline-summary");
    if (sum) {
      const note = document.createElement("div");
      note.className = "tl-saved";
      const evDate = (d.event && d.event.event_date) || "";
      note.textContent = (d.is_new ? t("timeline.saved") : t("timeline.exists")) + (evDate ? " · " + evDate : "");
      sum.prepend(note);
    }
    loadMemory();
  } catch (e) {
    alert(String(e.message || e));
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = t("timeline.add"); }
  }
}

async function openDoc(docType, fmt, directUrl) {
  if (!directUrl && !patientCtx) { alert(t("doc.need_patient")); return; }
  const url = directUrl || ("/api/v1/patients/" + encodeURIComponent(patientCtx) + "/documents/" + docType + "?format=" + fmt);
  let tab = null;
  if (fmt === "html") tab = window.open("about:blank", "_blank");
  try {
    const res = await fetch(url, { headers: authHeaders() });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      const d = data.detail;
      throw new Error(typeof d === "string" ? d : ((d && (d.message || d.code)) || ("HTTP " + res.status)));
    }
    if (fmt === "html") {
      const text = await res.text();
      if (tab) {
        tab.document.open();
        tab.document.write(text);
        tab.document.close();
        try { tab.document.title = docLabel(docType); } catch (e2) { /* ignore */ }
      } else {
        const obj = URL.createObjectURL(new Blob([text], { type: "text/html;charset=utf-8" }));
        window.open(obj, "_blank");
        setTimeout(() => URL.revokeObjectURL(obj), 60000);
      }
    } else {
      const blob = await res.blob();
      const obj = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = obj;
      a.download = docLabel(docType).replace(/\s+/g, "_") + "_" + (patientCtx || "patient") + ".docx";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(obj), 30000);
    }
  } catch (e) {
    if (tab) { try { tab.close(); } catch (e2) { /* ignore */ } }
    alert(t("doc.error") + "：" + String(e.message || e));
  }
}

if ($("event-add")) $("event-add").addEventListener("click", addEvent);
if ($("event-input")) $("event-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); addEvent(); }
});
document.querySelectorAll(".doc-item button").forEach((b) => {
  b.addEventListener("click", () => openDoc(b.dataset.doc, b.dataset.fmt));
});

/* ---------------- 就医摘要（供医护交接，不调模型） ---------------- */
async function generateHandoff() {
  const btn = $("handoff-btn");
  const copyBtn = $("handoff-copy");
  const pre = $("handoff-text");
  if (!patientCtx) {
    alert(t("handoff.need_patient"));
    return;
  }
  if (!pre || !copyBtn) return;
  if (btn) { btn.disabled = true; btn.textContent = t("handoff.loading"); }
  try {
    const d = await callApi("/api/v1/patients/" + encodeURIComponent(patientCtx) + "/summary");
    pre.textContent = d.text || "";
    pre.hidden = false;
    copyBtn.hidden = false;
    copyBtn.disabled = false;
    copyBtn.textContent = t("handoff.copy");
    copyBtn.dataset.text = d.text || "";
  } catch (e) {
    pre.textContent = t("handoff.error") + "：" + String(e.message || e);
    pre.hidden = false;
    copyBtn.hidden = true;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = t("handoff.generate"); }
  }
}

async function copyHandoff() {
  const copyBtn = $("handoff-copy");
  const text = copyBtn ? (copyBtn.dataset.text || "") : "";
  if (!text) return;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta); ta.select();
      document.execCommand("copy"); document.body.removeChild(ta);
    }
    if (copyBtn) {
      copyBtn.textContent = t("handoff.copied");
      setTimeout(() => { copyBtn.textContent = t("handoff.copy"); }, 1500);
    }
  } catch (e) { /* 剪贴板被拒时保留文本供手动复制 */ }
}

if ($("handoff-btn")) $("handoff-btn").addEventListener("click", generateHandoff);
if ($("handoff-copy")) $("handoff-copy").addEventListener("click", copyHandoff);

/* ---------------- 患者档案 ---------------- */
async function renderRecords() {
  const grid = $("records");
  if (!grid || $("panel-records").hidden) return;
  grid.innerHTML = "";
  const empty = document.createElement("p");
  empty.className = "records-empty";
  empty.textContent = t("records.loading");
  grid.appendChild(empty);

  let ids = [];
  try {
    const d = await callApi("/api/v1/patients");
    ids = d.patient_ids || [];
  } catch (e) {
    const msg = String(e.message || e);
    empty.textContent = /403/.test(msg) || /无权限|forbidden|not allowed/i.test(msg) ? t("records.no_access") : t("records.error");
    return;
  }
  grid.innerHTML = "";
  if (!ids.length) { empty.textContent = t("records.empty"); grid.appendChild(empty); return; }

  ids.forEach((id) => {
    const card = document.createElement("article");
    card.className = "record";
    const head = document.createElement("div");
    head.className = "record-id";
    head.textContent = id;
    const body = document.createElement("div");
    body.className = "record-body";
    body.textContent = t("records.loading");
    card.append(head, body);
    grid.appendChild(card);
    loadRecord(id, card);
  });
}

async function loadRecord(id, card) {
  const body = card.querySelector(".record-body");
  try {
    const d = await callApi("/api/v1/patients/" + encodeURIComponent(id));
    const p = d.patient || {};
    body.innerHTML = "";
    const rows = [
      [t("rec.name"), p.name],
      [t("rec.idcard"), p.id_card],
      [t("rec.phone"), p.phone],
      [t("rec.mrn"), p.mrn],
      [t("rec.diagnosis"), p.diagnosis],
    ];
    rows.forEach(([k, v]) => {
      if (v === undefined || v === null || v === "") return;
      const row = document.createElement("div");
      row.className = "record-row";
      const kk = document.createElement("span");
      kk.className = "record-k";
      kk.textContent = k;
      const vv = document.createElement("span");
      vv.className = "record-v";
      vv.textContent = v;
      row.append(kk, vv);
      body.appendChild(row);
    });
    const meds = Array.isArray(p.medications) ? p.medications : [];
    if (meds.length) {
      const tags = document.createElement("div");
      tags.className = "record-tags";
      meds.forEach((m) => {
        const s = document.createElement("span");
        s.className = "tag";
        s.textContent = m;
        tags.appendChild(s);
      });
      body.appendChild(tags);
    }
    const allg = Array.isArray(p.allergies) ? p.allergies : [];
    if (allg.length) {
      const row = document.createElement("div");
      row.className = "record-row";
      const kk = document.createElement("span");
      kk.className = "record-k";
      kk.textContent = t("rec.allergies");
      const vv = document.createElement("span");
      vv.className = "record-v";
      vv.textContent = allg.join(", ");
      row.append(kk, vv);
      body.appendChild(row);
    }
  } catch (e) {
    const msg = String(e.message || e);
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "record-error";
    err.textContent = /403/.test(msg) || /无权限|forbidden|not allowed/i.test(msg) ? t("records.no_access") : msg;
    body.appendChild(err);
  }
}

document.querySelectorAll(".role-pills [data-role]").forEach((b) => {
  b.addEventListener("click", () => {
    role = b.dataset.role;
    document.querySelectorAll(".role-pills [data-role]").forEach((x) => x.classList.toggle("active", x === b));
    $("role").value = role;
    renderRecords();
    loadMemory();
    loadTimeline();
    loadMemoryState();
  });
});
$("role").addEventListener("change", (e) => {
  role = e.target.value;
  document.querySelectorAll(".role-pills [data-role]").forEach((x) => x.classList.toggle("active", x.dataset.role === role));
  renderRecords();
  loadMemory();
  loadTimeline();
  loadMemoryState();
});
$("patient-sel").addEventListener("change", (e) => {
  patientCtx = e.target.value;
  const pre = $("handoff-text"), cp = $("handoff-copy");
  if (pre) { pre.hidden = true; pre.textContent = ""; }
  if (cp) { cp.hidden = true; cp.dataset.text = ""; }
  loadMemory();
  loadTimeline();
  loadMemoryState();
});
$("signin").addEventListener("click", () => { switchTab("qa"); document.getElementById("studio").scrollIntoView({ behavior: "smooth" }); });

/* ---------------- 初始化 ---------------- */
(async function init() {
  applyLang();

  try {
    const h = await callApi("/health");
    if (h.llm && h.llm.configured) statusState = { kind: "ready", model: h.llm.model || "" };
    else statusState = { kind: "nomodel", model: "" };
  } catch (e) {
    statusState = { kind: "offline", model: "" };
  }
  renderStatus();

  try {
    const d = await callApi("/api/v1/patients");
    const sel = $("patient-sel");
    (d.patient_ids || []).forEach((id) => {
      const o = document.createElement("option");
      o.value = id;
      o.textContent = id;
      sel.appendChild(o);
    });
  } catch (e) { /* 患者角色无枚举权限，忽略 */ }

  addMsg(t("chat.greeting"), "agent");
  switchTab("qa");
  loadTimeline();
})();
