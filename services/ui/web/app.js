(() => {
  const el = {
    appTitle: document.getElementById('app-title'),
    brandOrb: document.getElementById('brand-orb'),
    subStatus: document.getElementById('sub-status'),
    modeBadge: document.getElementById('mode-badge'),
    inactivityTimer: document.getElementById('inactivity-timer'),
    micMeterFill: document.getElementById('mic-meter-fill'),
    micDbfs: document.getElementById('mic-dbfs'),
    wakewordSelect: document.getElementById('wakeword-select'),
    toggleModeBtn: document.getElementById('toggle-mode-btn'),
    openRegisterBtn: document.getElementById('open-register-btn'),

    speakerModelCaption: document.getElementById('speaker-model-caption'),
    speakerCountChip: document.getElementById('speaker-count-chip'),
    currentSpeakerPanel: document.getElementById('current-speaker-panel'),
    currentSpeakerAvatar: document.getElementById('current-speaker-avatar'),
    currentSpeakerName: document.getElementById('current-speaker-name'),
    currentSpeakerScore: document.getElementById('current-speaker-score'),
    currentSpeakerDetail: document.getElementById('current-speaker-detail'),
    recentSpeakersList: document.getElementById('recent-speakers-list'),
    enrolledSpeakersList: document.getElementById('enrolled-speakers-list'),

    ollamaDot: document.getElementById('ollama-dot'),
    ollamaModelSelect: document.getElementById('ollama-model-select'),
    refreshOllamaBtn: document.getElementById('refresh-ollama-btn'),
    clearChatBtn: document.getElementById('clear-chat-btn'),
    chatMessages: document.getElementById('chat-messages'),
    chatForm: document.getElementById('chat-form'),
    chatInput: document.getElementById('chat-input'),

    ttsAutoplayToggle: document.getElementById('tts-autoplay-toggle'),
    ttsVoiceSelect: document.getElementById('tts-voice-select'),
    ttsSpeedRange: document.getElementById('tts-speed-range'),
    ttsSpeedLabel: document.getElementById('tts-speed-label'),
    ttsTestForm: document.getElementById('tts-test-form'),
    ttsTestInput: document.getElementById('tts-test-input'),
    ttsStopBtn: document.getElementById('tts-stop-btn'),

    logAutoScroll: document.getElementById('log-autoscroll'),
    clearLogsBtn: document.getElementById('clear-logs-btn'),
    logFilterPills: document.getElementById('log-filter-pills'),
    logSearch: document.getElementById('log-search'),
    logStream: document.getElementById('log-stream'),

    registerDialog: document.getElementById('register-dialog'),
    closeRegisterBtn: document.getElementById('close-register-btn'),
    registerSetupForm: document.getElementById('register-setup-form'),
    regNameInput: document.getElementById('reg-name-input'),
    regSamplesSelect: document.getElementById('reg-samples-select'),
    regLangSelect: document.getElementById('reg-lang-select'),
    regCollisionSelect: document.getElementById('reg-collision-select'),
    regSetupError: document.getElementById('reg-setup-error'),
    regCancelSetupBtn: document.getElementById('reg-cancel-setup-btn'),

    registerCaptureView: document.getElementById('register-capture-view'),
    regStepBadge: document.getElementById('reg-step-badge'),
    regPhaseLabel: document.getElementById('reg-phase-label'),
    regPromptText: document.getElementById('reg-prompt-text'),
    regVoicedCounter: document.getElementById('reg-voiced-counter'),
    regVoicedBar: document.getElementById('reg-voiced-bar'),
    regMicDb: document.getElementById('reg-mic-db'),
    regMicBar: document.getElementById('reg-mic-bar'),
    regStatusMsg: document.getElementById('reg-status-msg'),
    regCaptureError: document.getElementById('reg-capture-error'),
    regWarningBox: document.getElementById('reg-warning-box'),
    regWarningText: document.getElementById('reg-warning-text'),
    regWarnRetryBtn: document.getElementById('reg-warn-retry-btn'),
    regWarnKeepBtn: document.getElementById('reg-warn-keep-btn'),
    regAbortBtn: document.getElementById('reg-abort-btn'),
    regRecordBtn: document.getElementById('reg-record-btn'),
  };

  let latestState = null;
  let activeLogSource = 'all';
  let logSearchText = '';
  let lastLogSignature = '';
  let lastChatSignature = '';

  async function apiPost(path, payload = {}) {
    const resp = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    renderState(data);
    return data;
  }

  function formatCountdown(seconds) {
    if (seconds === null || seconds === undefined) return '--:--';
    const s = Math.max(0, Math.ceil(seconds));
    const mins = Math.floor(s / 60);
    const secs = s % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }

  function syncSelectOptions(selectEl, items, currentValue, getValue, getLabel) {
    const sig = items.map((item) => getValue(item)).join('|');
    if (selectEl.dataset.sig !== sig) {
      selectEl.innerHTML = '';
      for (const item of items) {
        const opt = document.createElement('option');
        opt.value = getValue(item);
        opt.textContent = getLabel(item);
        selectEl.appendChild(opt);
      }
      selectEl.dataset.sig = sig;
    }
    if (currentValue && selectEl.value !== currentValue && document.activeElement !== selectEl) {
      selectEl.value = currentValue;
    }
  }

  function renderHeader(state) {
    el.appTitle.textContent = state.title || 'Aiona Test Console';
    document.title = state.title || 'Aiona Test Console';

    const mode = state.mode || 'standby';
    const phase = state.activity_phase || 'idle';
    el.modeBadge.textContent = mode.toUpperCase();
    el.modeBadge.className = `mode-badge ${mode}`;
    el.brandOrb.className = `brand-orb ${mode}`;

    if (mode === 'standby') {
      el.subStatus.textContent = `Standby · Waiting for "${state.wakeword.display_name}"`;
      el.toggleModeBtn.textContent = 'Wake Now';
      el.toggleModeBtn.disabled = false;
    } else if (mode === 'registering') {
      el.subStatus.textContent = `Registering speaker · ${state.registration.speaker_name || ''}`;
      el.toggleModeBtn.textContent = 'Registering';
      el.toggleModeBtn.disabled = true;
    } else {
      el.subStatus.textContent = `Active · ${phase} (auto-standby on 5m idle)`;
      el.toggleModeBtn.textContent = 'Standby';
      el.toggleModeBtn.disabled = false;
    }

    el.inactivityTimer.textContent = formatCountdown(state.inactivity_remaining_seconds);
    el.micMeterFill.style.width = `${Math.round((state.mic.level || 0) * 100)}%`;
    el.micDbfs.textContent = state.mic.available
      ? `${state.mic.dbfs.toFixed(0)} dB`
      : (state.mic.enabled ? 'mic err' : 'no-mic');

    syncSelectOptions(
      el.wakewordSelect,
      state.wakeword.available_models || [state.wakeword.active_model],
      state.wakeword.active_model,
      (v) => v,
      (v) => v.replaceAll('_', ' ')
    );
  }

  function renderSpeakers(state) {
    const spk = state.speaker;
    el.speakerModelCaption.textContent = `Continuous identification · ${spk.model} (thr ${spk.threshold.toFixed(2)})`;
    el.speakerCountChip.textContent = `${spk.enrolled.length} registered`;

    const curr = spk.current;
    if (curr) {
      const matched = curr.name !== 'Unknown';
      el.currentSpeakerPanel.className = `current-speaker-panel${matched ? ' matched' : ''}`;
      el.currentSpeakerAvatar.textContent = curr.name.slice(0, 1).toUpperCase();
      el.currentSpeakerName.textContent = curr.name;
      el.currentSpeakerScore.textContent = `${Math.round(curr.score * 100)}%`;
      el.currentSpeakerDetail.textContent = matched
        ? `${curr.stage.toUpperCase()} · margin +${curr.margin.toFixed(3)} · ${curr.duration_sec}s @ ${curr.seen_at}`
        : `Closest: ${curr.closest || 'none'} · ${curr.duration_sec}s @ ${curr.seen_at}`;
    } else {
      el.currentSpeakerPanel.className = 'current-speaker-panel';
      el.currentSpeakerAvatar.textContent = '?';
      el.currentSpeakerName.textContent = 'No speaker detected yet';
      el.currentSpeakerScore.textContent = '--';
      el.currentSpeakerDetail.textContent = 'Wake Aiona or speak in active mode to identify continuously.';
    }

    el.recentSpeakersList.innerHTML = '';
    if (!spk.recent.length) {
      const span = document.createElement('span');
      span.className = 'muted';
      span.textContent = 'No recent speech segments';
      el.recentSpeakersList.appendChild(span);
    } else {
      for (const item of spk.recent) {
        const chip = document.createElement('span');
        chip.className = 'chip';
        chip.textContent = `${item.name} · ${Math.round(item.score * 100)}% (${item.age_sec}s ago)`;
        el.recentSpeakersList.appendChild(chip);
      }
    }

    el.enrolledSpeakersList.innerHTML = '';
    if (!spk.enrolled.length) {
      const span = document.createElement('span');
      span.className = 'muted';
      span.textContent = 'No profiles registered yet.';
      el.enrolledSpeakersList.appendChild(span);
    } else {
      for (const prof of spk.enrolled) {
        const item = document.createElement('div');
        item.className = 'enrolled-item';
        const label = document.createElement('span');
        label.textContent = `${prof.name} (${prof.samples} · ${prof.duration_sec}s)`;
        const rmBtn = document.createElement('button');
        rmBtn.type = 'button';
        rmBtn.className = 'enrolled-remove-btn';
        rmBtn.title = `Remove ${prof.name}`;
        rmBtn.textContent = '×';
        rmBtn.addEventListener('click', () => {
          apiPost('/api/speakers/remove', { name: prof.name }).catch((err) => alert(err.message));
        });
        item.append(label, rmBtn);
        el.enrolledSpeakersList.appendChild(item);
      }
    }
  }

  function renderChatAndTts(state) {
    const oll = state.ollama;
    el.ollamaDot.className = `status-dot${oll.reachable ? ' online' : ''}`;
    el.ollamaDot.title = oll.reachable ? 'Ollama connected' : (oll.error || 'Ollama offline');
    const models = oll.models && oll.models.length ? oll.models : [oll.model];
    syncSelectOptions(el.ollamaModelSelect, models, oll.model, (m) => m, (m) => m);

    const msgSig = state.messages.map((m) => `${m.time}|${m.role}|${m.text.length}`).join(';');
    if (msgSig !== lastChatSignature) {
      lastChatSignature = msgSig;
      el.chatMessages.innerHTML = '';
      if (!state.messages.length) {
        const empty = document.createElement('div');
        empty.className = 'empty-state';
        empty.textContent = 'Speak after wake word or send a message below to test Ollama + TTS.';
        el.chatMessages.appendChild(empty);
      } else {
        for (const msg of state.messages) {
          const bubble = document.createElement('div');
          bubble.className = `msg-bubble ${msg.role}`;
          const head = document.createElement('div');
          head.className = 'msg-head';
          const who = msg.role === 'user' ? (msg.speaker || 'User') : `Aiona (${msg.model || ''})`;
          const langTag = msg.language ? ` [${msg.language}]` : '';
          head.textContent = `${who}${langTag} · ${msg.time}`;
          const body = document.createElement('p');
          body.className = 'msg-body';
          body.textContent = msg.text;
          bubble.append(head, body);
          el.chatMessages.appendChild(bubble);
        }
        el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
      }
    }

    const tts = state.tts;
    el.ttsAutoplayToggle.checked = Boolean(tts.play_audio);
    if (document.activeElement !== el.ttsSpeedRange) {
      el.ttsSpeedRange.value = String(tts.length_scale);
    }
    el.ttsSpeedLabel.textContent = `${Number(tts.length_scale).toFixed(2)}×`;
    el.ttsStopBtn.disabled = !tts.speaking;
    syncSelectOptions(
      el.ttsVoiceSelect,
      tts.voices || [],
      tts.voice,
      (v) => v.id,
      (v) => `${v.label}${v.downloaded ? ' ✓' : ''}`
    );
  }

  function renderLogs(state) {
    const query = logSearchText.trim().toLowerCase();
    const filtered = state.logs.filter((entry) => {
      if (activeLogSource !== 'all' && entry.source !== activeLogSource) return false;
      if (query && !`${entry.source} ${entry.message}`.toLowerCase().includes(query)) return false;
      return true;
    });

    const sig = `${activeLogSource}|${query}|${filtered.length}|${filtered.length ? filtered[filtered.length - 1].id : 0}`;
    if (sig === lastLogSignature) return;
    lastLogSignature = sig;

    el.logStream.innerHTML = '';
    for (const entry of filtered) {
      const row = document.createElement('div');
      row.className = 'log-row';

      const timeEl = document.createElement('span');
      timeEl.className = 'log-time';
      timeEl.textContent = entry.time;

      const srcEl = document.createElement('span');
      srcEl.className = `log-src src-${entry.source}`;
      srcEl.textContent = entry.source;

      const msgEl = document.createElement('span');
      msgEl.className = `log-msg level-${entry.level}`;
      msgEl.textContent = entry.message;

      row.append(timeEl, srcEl, msgEl);
      el.logStream.appendChild(row);
    }

    if (el.logAutoScroll.checked) {
      el.logStream.scrollTop = el.logStream.scrollHeight;
    }
  }

  function renderRegistrationModal(state) {
    const reg = state.registration || {};
    if (!reg.active) {
      el.registerSetupForm.hidden = false;
      el.registerCaptureView.hidden = true;
      if (reg.phase === 'done' && el.registerDialog.open) {
        el.registerDialog.close('done');
      }
      return;
    }

    if (!el.registerDialog.open) {
      el.registerDialog.showModal();
    }
    el.registerSetupForm.hidden = true;
    el.registerCaptureView.hidden = false;

    el.regStepBadge.textContent = `Sample ${reg.current_step} / ${reg.total_steps}`;
    el.regPhaseLabel.textContent = reg.phase || '';
    el.regPromptText.textContent = reg.prompt_text || '';
    const voiced = Number(reg.voiced_sec || 0);
    const target = Math.max(0.1, Number(reg.target_sec || 2.5));
    el.regVoicedCounter.textContent = `${voiced.toFixed(1)}s / ${target.toFixed(1)}s`;
    el.regVoicedBar.style.width = `${Math.min(100, Math.round((voiced / target) * 100))}%`;
    el.regMicBar.style.width = `${Math.round((state.mic.level || 0) * 100)}%`;
    el.regMicDb.textContent = `${Number(state.mic.dbfs || -120).toFixed(0)} dB`;
    el.regStatusMsg.textContent = reg.message || '';

    if (reg.error) {
      el.regCaptureError.textContent = reg.error;
      el.regCaptureError.hidden = false;
    } else {
      el.regCaptureError.hidden = true;
    }

    if (reg.phase === 'warning_choice' && reg.warning) {
      el.regWarningText.textContent = reg.warning;
      el.regWarningBox.hidden = false;
    } else {
      el.regWarningBox.hidden = true;
    }

    el.regRecordBtn.disabled = reg.phase === 'recording' || reg.phase === 'processing' || reg.phase === 'warning_choice';
    el.regRecordBtn.textContent = reg.phase === 'recording' ? 'Recording...' : 'Record Sample';
  }

  function renderState(state) {
    latestState = state;
    renderHeader(state);
    renderSpeakers(state);
    renderChatAndTts(state);
    renderLogs(state);
    renderRegistrationModal(state);
  }

  // Event Listeners
  el.toggleModeBtn.addEventListener('click', () => {
    const next = latestState && latestState.mode === 'standby' ? 'active' : 'standby';
    apiPost('/api/mode', { mode: next }).catch((err) => alert(err.message));
  });

  el.wakewordSelect.addEventListener('change', () => {
    apiPost('/api/wakeword/model', { model: el.wakewordSelect.value }).catch((err) => alert(err.message));
  });

  el.ollamaModelSelect.addEventListener('change', () => {
    apiPost('/api/ollama/model', { model: el.ollamaModelSelect.value }).catch((err) => alert(err.message));
  });

  el.refreshOllamaBtn.addEventListener('click', () => {
    apiPost('/api/ollama/refresh').catch((err) => alert(err.message));
  });

  el.clearChatBtn.addEventListener('click', () => {
    apiPost('/api/chat/clear').catch((err) => alert(err.message));
  });

  el.chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = el.chatInput.value.trim();
    if (!text) return;
    el.chatInput.value = '';
    apiPost('/api/chat', { text }).catch((err) => alert(err.message));
  });

  el.ttsVoiceSelect.addEventListener('change', () => {
    apiPost('/api/tts/settings', { voice: el.ttsVoiceSelect.value, pinned: true }).catch((err) => alert(err.message));
  });

  el.ttsSpeedRange.addEventListener('input', () => {
    el.ttsSpeedLabel.textContent = `${Number(el.ttsSpeedRange.value).toFixed(2)}×`;
  });

  el.ttsSpeedRange.addEventListener('change', () => {
    apiPost('/api/tts/settings', { length_scale: Number(el.ttsSpeedRange.value) }).catch((err) => alert(err.message));
  });

  el.ttsAutoplayToggle.addEventListener('change', () => {
    apiPost('/api/tts/settings', { play_audio: el.ttsAutoplayToggle.checked }).catch((err) => alert(err.message));
  });

  el.ttsTestForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = el.ttsTestInput.value.trim();
    if (!text) return;
    apiPost('/api/tts/test', {
      text,
      voice: el.ttsVoiceSelect.value,
      length_scale: Number(el.ttsSpeedRange.value),
    }).catch((err) => alert(err.message));
  });

  el.ttsStopBtn.addEventListener('click', () => {
    apiPost('/api/tts/stop').catch((err) => alert(err.message));
  });

  el.clearLogsBtn.addEventListener('click', () => {
    apiPost('/api/logs/clear').catch((err) => alert(err.message));
  });

  el.logFilterPills.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-source]');
    if (!btn) return;
    activeLogSource = btn.dataset.source;
    for (const pill of el.logFilterPills.querySelectorAll('.pill')) {
      pill.classList.toggle('active', pill === btn);
    }
    if (latestState) renderLogs(latestState);
  });

  el.logSearch.addEventListener('input', () => {
    logSearchText = el.logSearch.value;
    if (latestState) renderLogs(latestState);
  });

  // Dialog Handling (per modern-web-guidance)
  el.openRegisterBtn.addEventListener('click', () => {
    el.regSetupError.hidden = true;
    el.registerDialog.showModal();
  });

  el.closeRegisterBtn.addEventListener('click', () => el.registerDialog.close('cancel'));
  el.regCancelSetupBtn.addEventListener('click', () => el.registerDialog.close('cancel'));

  el.registerDialog.addEventListener('close', () => {
    const ret = el.registerDialog.returnValue;
    el.registerDialog.returnValue = '';
    if (ret !== 'done' && latestState && latestState.registration && latestState.registration.active) {
      apiPost('/api/register/cancel').catch(() => {});
    }
  });

  el.registerSetupForm.addEventListener('submit', (e) => {
    e.preventDefault();
    el.regSetupError.hidden = true;
    apiPost('/api/register/start', {
      name: el.regNameInput.value.trim(),
      samples: Number(el.regSamplesSelect.value),
      language: el.regLangSelect.value,
      collision_mode: el.regCollisionSelect.value,
    }).catch((err) => {
      el.regSetupError.textContent = err.message;
      el.regSetupError.hidden = false;
    });
  });

  el.regRecordBtn.addEventListener('click', () => {
    apiPost('/api/register/capture').catch((err) => {
      el.regCaptureError.textContent = err.message;
      el.regCaptureError.hidden = false;
    });
  });

  el.regWarnRetryBtn.addEventListener('click', () => {
    apiPost('/api/register/warning', { keep: false }).catch(() => {});
  });

  el.regWarnKeepBtn.addEventListener('click', () => {
    apiPost('/api/register/warning', { keep: true }).catch(() => {});
  });

  el.regAbortBtn.addEventListener('click', () => {
    apiPost('/api/register/cancel').finally(() => el.registerDialog.close('cancel'));
  });

  // Live SSE connection + initial state fetch
  fetch('/api/state')
    .then((r) => r.json())
    .then(renderState)
    .catch(() => {});

  const events = new EventSource('/api/events');
  events.addEventListener('state', (evt) => {
    try {
      renderState(JSON.parse(evt.data));
    } catch {
      // Ignore malformed chunk
    }
  });
})();
