/* ═══════════════════════════════════════════════════════════
   CryptoSignal AI — Gemini Chatbot Module
   ═══════════════════════════════════════════════════════════ */

'use strict';

const CHAT_STORAGE_KEY = 'cryptosignal_gemini_key';
const CHAT_HISTORY_KEY = 'cryptosignal_chat_history';
const MAX_HISTORY      = 40;   // max messages in DOM

// Suggested questions
const QUICK_QUESTIONS = [
  'Should I buy Bitcoin today?',
  'What does the current signal mean?',
  'Is now a good time to sell?',
  'What is the confidence level?',
  'Explain the HOLD signal',
  'What do the models see right now?',
];

let chatHistory = [];   // [{role, text, ts}]
let isTyping    = false;

// ── Toggle Chat Window ────────────────────────────────────
function toggleChat() {
  const win = document.getElementById('chat-window');
  const isHidden = win.classList.contains('hidden');
  win.classList.toggle('hidden');
  if (isHidden) {
    checkApiKey();
    setTimeout(() => document.getElementById('chat-input').focus(), 200);
  }
}

function closeChat() {
  document.getElementById('chat-window').classList.add('hidden');
}

// ── API Key Management ────────────────────────────────────
function checkApiKey() {
  const key = localStorage.getItem(CHAT_STORAGE_KEY);
  const keySection = document.getElementById('chat-key-section');
  const chatBody   = document.getElementById('chat-body');
  if (key) {
    keySection.classList.add('hidden');
    chatBody.classList.remove('hidden');
    if (chatHistory.length === 0) addWelcomeMessage();
  } else {
    keySection.classList.remove('hidden');
    chatBody.classList.add('hidden');
  }
}

function saveApiKey() {
  const key = document.getElementById('chat-api-key-input').value.trim();
  if (!key) { shakeInput('chat-api-key-input'); return; }
  localStorage.setItem(CHAT_STORAGE_KEY, key);
  checkApiKey();
}

function clearApiKey() {
  localStorage.removeItem(CHAT_STORAGE_KEY);
  chatHistory = [];
  document.getElementById('chat-messages').innerHTML = '';
  checkApiKey();
}

// ── Welcome Message ───────────────────────────────────────
function addWelcomeMessage() {
  addBotMessage(
    "👋 Hi! I'm CryptoSignal AI, your Bitcoin market assistant.\n\n" +
    "I use real-time Binance data and our ensemble ML model to answer your questions. " +
    "Ask me anything about the current Bitcoin market!",
    false
  );
  renderQuickQuestions();
}

function renderQuickQuestions() {
  const msgs = document.getElementById('chat-messages');
  const qDiv = document.createElement('div');
  qDiv.className = 'quick-questions';
  qDiv.id = 'quick-q';
  qDiv.innerHTML = QUICK_QUESTIONS.map(q =>
    `<button class="quick-q-btn" onclick="sendQuick('${q}')">${q}</button>`
  ).join('');
  msgs.appendChild(qDiv);
  scrollChat();
}

function sendQuick(q) {
  const qqEl = document.getElementById('quick-q');
  if (qqEl) qqEl.remove();
  sendMessage(q);
}

// ── Send Message ──────────────────────────────────────────
async function sendMessage(messageOverride) {
  if (isTyping) return;

  const inputEl = document.getElementById('chat-input');
  const message = messageOverride || inputEl.value.trim();
  if (!message) { shakeInput('chat-input'); return; }

  const apiKey = localStorage.getItem(CHAT_STORAGE_KEY);
  if (!apiKey) { checkApiKey(); return; }

  inputEl.value = '';
  addUserMessage(message);
  isTyping = true;
  updateSendBtn(true);

  // Show typing indicator
  const typingId = addTypingIndicator();

  try {
    const res = await fetch('/api/chat', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ message, api_key: apiKey }),
    });
    const data = await res.json();

    removeElement(typingId);

    if (!res.ok) {
      if (res.status === 401) {
        addBotMessage('❌ Invalid API key. Please update your Gemini API key.', true);
        clearApiKey();
      } else {
        addBotMessage('❌ ' + (data.error || 'Something went wrong. Please try again.'), true);
      }
    } else {
      addBotMessage(data.response, false, {
        signal:     data.signal,
        confidence: data.confidence,
        price:      data.price,
      });
    }
  } catch (e) {
    removeElement(typingId);
    addBotMessage('❌ Network error. Make sure the server is running.', true);
  } finally {
    isTyping = false;
    updateSendBtn(false);
  }
}

// ── Message Builders ──────────────────────────────────────
function addUserMessage(text) {
  const msgs = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = 'chat-msg user-msg';
  div.innerHTML = `
    <div class="msg-bubble user-bubble">${escHtml(text)}</div>
    <div class="msg-meta">${timeStr()}</div>
  `;
  msgs.appendChild(div);
  chatHistory.push({ role: 'user', text, ts: Date.now() });
  trimHistory();
  scrollChat();
}

function addBotMessage(text, isError = false, meta = null) {
  const msgs = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = 'chat-msg bot-msg';

  let metaHtml = '';
  if (meta && meta.signal) {
    metaHtml = `<div class="msg-signal-badge ${meta.signal}">
      ${meta.signal} · ${meta.confidence}% confidence · $${parseFloat(meta.price || 0).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2})}
    </div>`;
  }

  // Format text: convert newlines to <br>
  const formatted = escHtml(text).replace(/\n/g, '<br>');

  div.innerHTML = `
    <div class="bot-avatar">⚡</div>
    <div class="bot-msg-body">
      <div class="msg-bubble bot-bubble${isError ? ' error-bubble' : ''}">${formatted}</div>
      ${metaHtml}
      <div class="msg-meta">${timeStr()}</div>
    </div>
  `;
  msgs.appendChild(div);
  chatHistory.push({ role: 'bot', text, ts: Date.now() });
  trimHistory();
  scrollChat();
}

function addTypingIndicator() {
  const msgs = document.getElementById('chat-messages');
  const id   = 'typing-' + Date.now();
  const div  = document.createElement('div');
  div.id        = id;
  div.className = 'chat-msg bot-msg';
  div.innerHTML = `
    <div class="bot-avatar">⚡</div>
    <div class="bot-msg-body">
      <div class="msg-bubble bot-bubble typing-bubble">
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
      </div>
    </div>
  `;
  msgs.appendChild(div);
  scrollChat();
  return id;
}

// ── Helpers ───────────────────────────────────────────────
function scrollChat() {
  const msgs = document.getElementById('chat-messages');
  setTimeout(() => msgs.scrollTo({ top: msgs.scrollHeight, behavior: 'smooth' }), 50);
}

function trimHistory() {
  const msgs  = document.getElementById('chat-messages');
  const nodes = msgs.querySelectorAll('.chat-msg');
  if (nodes.length > MAX_HISTORY) {
    for (let i = 0; i < nodes.length - MAX_HISTORY; i++) nodes[i].remove();
  }
}

function removeElement(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

function updateSendBtn(loading) {
  const btn = document.getElementById('chat-send-btn');
  if (btn) {
    btn.textContent = loading ? '…' : '↑';
    btn.disabled    = loading;
  }
}

function shakeInput(id) {
  const el = document.getElementById(id);
  if (!el) return;
  el.style.animation = 'shake 0.3s ease';
  setTimeout(() => el.style.animation = '', 400);
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function timeStr() {
  return new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: false });
}

// ── Init ──────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('chat-fab').addEventListener('click', toggleChat);
  document.getElementById('chat-close-btn').addEventListener('click', closeChat);
  document.getElementById('chat-send-btn').addEventListener('click', () => sendMessage());
  document.getElementById('chat-save-key-btn').addEventListener('click', saveApiKey);
  document.getElementById('chat-clear-key-btn').addEventListener('click', () => {
    if (confirm('Remove saved API key?')) clearApiKey();
  });

  document.getElementById('chat-input').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });
  document.getElementById('chat-api-key-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') saveApiKey();
  });
});
