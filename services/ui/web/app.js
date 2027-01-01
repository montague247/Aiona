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
    coronaCanvas: document.getElementById('corona-canvas'),
    coronaHeadline: document.getElementById('corona-headline'),
    coronaDetail: document.getElementById('corona-detail'),
    coronaOutputDb: document.getElementById('corona-output-db'),
    coronaVoiceChip: document.getElementById('corona-voice-chip'),
    pipelineCaption: document.getElementById('pipeline-caption'),
    chatModelChip: document.getElementById('chat-model-chip'),
    ttsActiveCaption: document.getElementById('tts-active-caption'),
    ttsAutoplayChip: document.getElementById('tts-autoplay-chip'),

    settingsDetails: document.getElementById('settings-details'),
    settingsWakewordChip: document.getElementById('settings-wakeword-chip'),
    settingsOllamaChip: document.getElementById('settings-ollama-chip'),
    settingsTtsChip: document.getElementById('settings-tts-chip'),
    cbPromptScope: document.getElementById('cb-prompt-scope'),
    cbPromptSelect: document.getElementById('cb-prompt-select'),
    cbExagRange: document.getElementById('cb-exag-range'),
    cbExagLabel: document.getElementById('cb-exag-label'),
    cbCfgRange: document.getElementById('cb-cfg-range'),
    cbCfgLabel: document.getElementById('cb-cfg-label'),
    cbTempRange: document.getElementById('cb-temp-range'),
    cbTempLabel: document.getElementById('cb-temp-label'),

    debugLogDetails: document.getElementById('debug-log-details'),
    logCountChip: document.getElementById('log-count-chip'),
    logErrorChip: document.getElementById('log-error-chip'),
    logLatestPreview: document.getElementById('log-latest-preview'),
    logPinOpen: document.getElementById('log-pin-open'),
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

  const coronaState = {
    level: 0,
    targetLevel: 0,
    bands: new Array(24).fill(0),
    targetBands: new Array(24).fill(0),
    speaking: false,
    mode: 'standby',
    phase: 'idle',
  };

  function getCoronaPalette(mode, phase, speaking) {
    if (speaking || phase === 'speaking') {
      return { inner: '#8ff5e3', mid: '#54c7bc', outer: '#67d9a6', gold: '#ebb35e' };
    }
    if (phase === 'thinking') {
      return { inner: '#b8ccff', mid: '#88a7f2', outer: '#54c7bc', gold: '#ebb35e' };
    }
    if (mode === 'registering') {
      return { inner: '#f3d08f', mid: '#88a7f2', outer: '#54c7bc', gold: '#fae3a8' };
    }
    if (mode === 'standby') {
      return { inner: '#fae3a8', mid: '#ebb35e', outer: '#a87c39', gold: '#f7da9c' };
    }
    return { inner: '#82ece0', mid: '#54c7bc', outer: '#67d9a6', gold: '#ebb35e' };
  }

  function startCoronaAnimation() {
    const canvas = el.coronaCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    function drawFrame(nowMs) {
      const dpr = window.devicePixelRatio || 1;
      const cssW = canvas.clientWidth || 176;
      const cssH = canvas.clientHeight || 176;
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cssW, cssH);

      coronaState.level += (coronaState.targetLevel - coronaState.level) * 0.24;
      for (let i = 0; i < coronaState.bands.length; i++) {
        coronaState.bands[i] += (coronaState.targetBands[i] - coronaState.bands[i]) * 0.28;
      }

      const t = nowMs * 0.001;
      const cx = cssW * 0.5;
      const cy = cssH * 0.5;
      const coreRadius = Math.min(cssW, cssH) * 0.21;
      const palette = getCoronaPalette(coronaState.mode, coronaState.phase, coronaState.speaking);
      const lvl = coronaState.level;
      const ambientPulse = 0.5 + 0.5 * Math.sin(t * (coronaState.speaking ? 4.2 : 1.7));

      // Outer atmospheric corona halo (teal core blended with warm gold ring)
      const haloRadius = coreRadius * (2.05 + lvl * 0.95 + ambientPulse * 0.08);
      const haloGrad = ctx.createRadialGradient(cx, cy, coreRadius * 0.7, cx, cy, haloRadius);
      haloGrad.addColorStop(0, `${palette.mid}55`);
      haloGrad.addColorStop(0.45, `${palette.gold}28`);
      haloGrad.addColorStop(0.74, `${palette.outer}1c`);
      haloGrad.addColorStop(1, 'rgba(13, 22, 28, 0)');
      ctx.fillStyle = haloGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, haloRadius, 0, Math.PI * 2);
      ctx.fill();

      // Harmonic radial corona envelope (mirrored FFT bands + subtle organic wave)
      const pointCount = 64;
      const bandLen = coronaState.bands.length;
      const computePoint = (idx, layerScale, phaseShift) => {
        const theta = (idx / pointCount) * Math.PI * 2;
        const mirrorPos = Math.abs(((idx % pointCount) / pointCount) * 2 - 1);
        const bandFloat = mirrorPos * (bandLen - 1);
        const b0 = Math.floor(bandFloat);
        const b1 = Math.min(bandLen - 1, b0 + 1);
        const frac = bandFloat - b0;
        const energy = coronaState.bands[b0] * (1 - frac) + coronaState.bands[b1] * frac;
        const ripple = Math.sin(theta * 5 + t * (coronaState.speaking ? 4.8 : 1.6) + phaseShift) * 0.5 + 0.5;
        const idleBreath = 2.0 + ripple * (coronaState.mode === 'active' ? 3.5 : 2.0);
        const voiceFlare = energy * (22.0 + lvl * 18.0) * layerScale;
        const r = coreRadius + 5.0 + idleBreath + voiceFlare;
        return {
          x: cx + Math.cos(theta) * r,
          y: cy + Math.sin(theta) * r,
          theta,
          energy,
          r,
        };
      };

      const drawCoronaLayer = (layerScale, phaseShift, fillAlpha, strokeAlpha, rimColor) => {
        const pts = [];
        for (let i = 0; i < pointCount; i++) {
          pts.push(computePoint(i, layerScale, phaseShift));
        }
        ctx.beginPath();
        for (let i = 0; i < pointCount; i++) {
          const curr = pts[i];
          const next = pts[(i + 1) % pointCount];
          const midX = (curr.x + next.x) * 0.5;
          const midY = (curr.y + next.y) * 0.5;
          if (i === 0) {
            const prev = pts[pointCount - 1];
            ctx.moveTo((prev.x + curr.x) * 0.5, (prev.y + curr.y) * 0.5);
          }
          ctx.quadraticCurveTo(curr.x, curr.y, midX, midY);
        }
        ctx.closePath();

        const layerGrad = ctx.createRadialGradient(cx, cy, coreRadius * 0.85, cx, cy, coreRadius + 46);
        layerGrad.addColorStop(0, `${rimColor}${fillAlpha}`);
        layerGrad.addColorStop(0.65, `${palette.mid}${fillAlpha}`);
        layerGrad.addColorStop(1, 'rgba(13, 22, 28, 0)');
        ctx.fillStyle = layerGrad;
        ctx.fill();

        ctx.strokeStyle = `${rimColor}${strokeAlpha}`;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      };

      drawCoronaLayer(1.18, 0.0, '24', '88', palette.gold);
      drawCoronaLayer(0.86, 1.4, '38', 'aa', palette.inner);

      // Solar rays during active output speech
      if (lvl > 0.03) {
        ctx.lineCap = 'round';
        for (let i = 0; i < pointCount; i += 2) {
          const pt = computePoint(i, 1.15, 0.4);
          const rayLen = 4 + pt.energy * (14 + lvl * 12);
          const rayHex = (i / 2) % 3 === 0 ? palette.gold : palette.inner;
          ctx.strokeStyle = `${rayHex}${Math.min(190, Math.round(52 + pt.energy * 140)).toString(16).padStart(2, '0')}`;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(pt.theta) * (coreRadius + 3), cy + Math.sin(pt.theta) * (coreRadius + 3));
          ctx.lineTo(cx + Math.cos(pt.theta) * (pt.r + rayLen * 0.35), cy + Math.sin(pt.theta) * (pt.r + rayLen * 0.35));
          ctx.stroke();
        }
      }

      // Inner luminous orb core with subtle golden resonance ring
      const coreGrad = ctx.createRadialGradient(cx - coreRadius * 0.25, cy - coreRadius * 0.25, 4, cx, cy, coreRadius);
      coreGrad.addColorStop(0, '#364b52');
      coreGrad.addColorStop(0.65, '#12212a');
      coreGrad.addColorStop(1, '#0b141a');
      ctx.fillStyle = coreGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, coreRadius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = palette.inner;
      ctx.lineWidth = 2.0 + lvl * 1.4;
      ctx.stroke();

      ctx.strokeStyle = `${palette.gold}99`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, coreRadius * 0.56, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = `${palette.gold}cc`;
      ctx.beginPath();
      ctx.arc(cx, cy, coreRadius * 0.16, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();
      requestAnimationFrame(drawFrame);
    }

    requestAnimationFrame(drawFrame);
  }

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

  function formatIdleDuration(seconds) {
    const s = Math.max(1, Math.round(Number(seconds || 60)));
    return s % 60 === 0 ? `${s / 60}m` : `${s}s`;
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
      el.subStatus.textContent = `Active · ${phase} (auto-standby on ${formatIdleDuration(state.inactivity_timeout_seconds)} idle)`;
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
    if (el.settingsWakewordChip) {
      el.settingsWakewordChip.textContent = `Wakeword: ${state.wakeword.display_name || state.wakeword.active_model || '--'}`;
    }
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
    coronaState.targetLevel = Number(tts.output_level || 0);
    coronaState.speaking = Boolean(tts.speaking);
    coronaState.mode = state.mode || 'standby';
    coronaState.phase = state.activity_phase || 'idle';
    if (Array.isArray(tts.output_bands) && tts.output_bands.length === coronaState.bands.length) {
      coronaState.targetBands = tts.output_bands.map((v) => Number(v || 0));
    }

    if (el.coronaHeadline) {
      if (tts.speaking) {
        el.coronaHeadline.textContent = 'Speaking · Output Voice Active';
        el.coronaDetail.textContent = 'Corona flares respond live to Aiona synthesized voice frequencies.';
      } else if (state.activity_phase === 'thinking') {
        el.coronaHeadline.textContent = 'Thinking · Generating Ollama Reply';
        el.coronaDetail.textContent = 'Waiting for local Ollama response before TTS playback.';
      } else if (state.mode === 'standby') {
        el.coronaHeadline.textContent = `Standby · Waiting for "${state.wakeword.display_name}"`;
        el.coronaDetail.textContent = 'Say the wake word or click Wake Now to start conversation.';
      } else if (state.mode === 'registering') {
        el.coronaHeadline.textContent = `Enrolling · ${state.registration.speaker_name || 'Speaker'}`;
        el.coronaDetail.textContent = 'Guided voice enrollment in progress.';
      } else {
        el.coronaHeadline.textContent = 'Active · Listening for Speech';
        el.coronaDetail.textContent = 'Continuous speaker identification and STT ready.';
      }
      el.coronaOutputDb.textContent = tts.speaking
        ? `Output: ${Number(tts.output_dbfs || -120).toFixed(0)} dB`
        : 'Output: idle';
      const voiceName = (tts.voice || '--').split('/').pop().replace('.onnx', '');
      el.coronaVoiceChip.textContent = `Voice: ${voiceName}`;
    }

    if (el.pipelineCaption) {
      const backend = String(tts.voice || '').toLowerCase().startsWith('chatterbox')
        ? 'Chatterbox V3'
        : 'Piper';
      el.pipelineCaption.textContent = `STT (${state.stt.model}) → Ollama (${oll.model}) → TTS (${backend})`;
    }
    if (el.chatModelChip) {
      el.chatModelChip.textContent = oll.model || 'Ollama';
    }
    if (el.settingsOllamaChip) {
      el.settingsOllamaChip.textContent = `LLM: ${oll.model || '--'}`;
    }
    const voiceShort = (tts.voice || '--').split('/').pop().replace('.onnx', '');
    const speedStr = `${Number(tts.length_scale).toFixed(2)}×`;
    const autoOn = Boolean(tts.play_audio);
    if (el.ttsActiveCaption) {
      el.ttsActiveCaption.textContent = `${voiceShort} · ${speedStr}`;
    }
    if (el.ttsAutoplayChip) {
      el.ttsAutoplayChip.textContent = `Auto-speak: ${autoOn ? 'On' : 'Off'}`;
    }
    if (el.settingsTtsChip) {
      el.settingsTtsChip.textContent = `Voice: ${voiceShort} · ${speedStr}`;
    }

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

    if (el.cbPromptSelect) {
      const scope = el.cbPromptScope ? el.cbPromptScope.value : 'global';
      const byLang = tts.chatterbox_audio_prompts_by_language || {};
      const baseOpts = tts.chatterbox_prompt_options || [{ id: 'auto', label: 'Auto (Clean Female)' }];
      const scopedOpts = scope === 'global'
        ? baseOpts
        : [{ id: 'inherit', label: 'Inherit Global Setting' }, ...baseOpts];
      const currentPrompt = scope === 'global'
        ? (tts.chatterbox_audio_prompt || 'auto')
        : (byLang[scope] || 'inherit');
      syncSelectOptions(
        el.cbPromptSelect,
        scopedOpts,
        currentPrompt,
        (o) => o.id,
        (o) => o.label
      );
    }
    if (el.cbExagRange && document.activeElement !== el.cbExagRange) {
      const ex = Number(tts.chatterbox_exaggeration ?? 0.5);
      el.cbExagRange.value = String(ex);
      if (el.cbExagLabel) el.cbExagLabel.textContent = ex.toFixed(2);
    }
    if (el.cbCfgRange && document.activeElement !== el.cbCfgRange) {
      const cfg = Number(tts.chatterbox_cfg_weight ?? 0.5);
      el.cbCfgRange.value = String(cfg);
      if (el.cbCfgLabel) el.cbCfgLabel.textContent = cfg.toFixed(2);
    }
    if (el.cbTempRange && document.activeElement !== el.cbTempRange) {
      const tmp = Number(tts.chatterbox_temperature ?? 0.8);
      el.cbTempRange.value = String(tmp);
      if (el.cbTempLabel) el.cbTempLabel.textContent = tmp.toFixed(2);
    }
  }

  function renderLogs(state) {
    const totalCount = state.logs.length;
    const errCount = state.logs.filter((entry) => entry.level === 'error').length;
    if (el.logCountChip) {
      el.logCountChip.textContent = `${totalCount} ${totalCount === 1 ? 'event' : 'events'}`;
    }
    if (el.logErrorChip) {
      el.logErrorChip.hidden = errCount === 0;
      el.logErrorChip.textContent = `${errCount} ${errCount === 1 ? 'error' : 'errors'}`;
    }
    if (el.logLatestPreview) {
      if (totalCount > 0) {
        const latest = state.logs[totalCount - 1];
        el.logLatestPreview.textContent = `[${latest.time}] [${latest.source.toUpperCase()}] ${latest.message}`;
      } else {
        el.logLatestPreview.textContent = 'Idle — auto-collapses when unused';
      }
    }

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

  if (el.cbPromptScope) {
    el.cbPromptScope.addEventListener('change', () => {
      if (latestState) renderChatAndTts(latestState);
    });
  }
  if (el.cbPromptSelect) {
    el.cbPromptSelect.addEventListener('change', () => {
      const scope = el.cbPromptScope ? el.cbPromptScope.value : 'global';
      apiPost('/api/tts/settings', {
        chatterbox_prompt_lang: scope,
        chatterbox_audio_prompt: el.cbPromptSelect.value,
      }).catch((err) => alert(err.message));
    });
  }
  if (el.cbExagRange) {
    el.cbExagRange.addEventListener('input', () => {
      if (el.cbExagLabel) el.cbExagLabel.textContent = Number(el.cbExagRange.value).toFixed(2);
    });
    el.cbExagRange.addEventListener('change', () => {
      apiPost('/api/tts/settings', {
        chatterbox_exaggeration: Number(el.cbExagRange.value),
      }).catch((err) => alert(err.message));
    });
  }
  if (el.cbCfgRange) {
    el.cbCfgRange.addEventListener('input', () => {
      if (el.cbCfgLabel) el.cbCfgLabel.textContent = Number(el.cbCfgRange.value).toFixed(2);
    });
    el.cbCfgRange.addEventListener('change', () => {
      apiPost('/api/tts/settings', {
        chatterbox_cfg_weight: Number(el.cbCfgRange.value),
      }).catch((err) => alert(err.message));
    });
  }
  if (el.cbTempRange) {
    el.cbTempRange.addEventListener('input', () => {
      if (el.cbTempLabel) el.cbTempLabel.textContent = Number(el.cbTempRange.value).toFixed(2);
    });
    el.cbTempRange.addEventListener('change', () => {
      apiPost('/api/tts/settings', {
        chatterbox_temperature: Number(el.cbTempRange.value),
      }).catch((err) => alert(err.message));
    });
  }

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

  // Debug log auto-collapse after 45s when not hovered, focused, or pinned
  const LOG_AUTO_COLLAPSE_MS = 45000;
  let logCollapseTimer = null;
  let logPointerInside = false;

  function scheduleLogAutoCollapse() {
    if (logCollapseTimer) {
      clearTimeout(logCollapseTimer);
      logCollapseTimer = null;
    }
    if (!el.debugLogDetails || !el.debugLogDetails.open) return;
    if ((el.logPinOpen && el.logPinOpen.checked) || logPointerInside) return;
    if (el.debugLogDetails.contains(document.activeElement)) return;
    logCollapseTimer = setTimeout(() => {
      if (
        el.debugLogDetails &&
        el.debugLogDetails.open &&
        !(el.logPinOpen && el.logPinOpen.checked) &&
        !logPointerInside &&
        !el.debugLogDetails.contains(document.activeElement)
      ) {
        el.debugLogDetails.open = false;
      }
    }, LOG_AUTO_COLLAPSE_MS);
  }

  if (el.debugLogDetails) {
    el.debugLogDetails.addEventListener('toggle', () => {
      if (el.debugLogDetails.open) {
        scheduleLogAutoCollapse();
        if (el.logAutoScroll && el.logAutoScroll.checked) {
          el.logStream.scrollTop = el.logStream.scrollHeight;
        }
      } else if (logCollapseTimer) {
        clearTimeout(logCollapseTimer);
        logCollapseTimer = null;
      }
    });
    el.debugLogDetails.addEventListener('pointerenter', () => {
      logPointerInside = true;
      if (logCollapseTimer) clearTimeout(logCollapseTimer);
    });
    el.debugLogDetails.addEventListener('pointerleave', () => {
      logPointerInside = false;
      scheduleLogAutoCollapse();
    });
    el.debugLogDetails.addEventListener('focusin', () => {
      if (logCollapseTimer) clearTimeout(logCollapseTimer);
    });
    el.debugLogDetails.addEventListener('focusout', () => {
      setTimeout(scheduleLogAutoCollapse, 0);
    });
    for (const evtName of ['click', 'scroll', 'input']) {
      el.debugLogDetails.addEventListener(evtName, scheduleLogAutoCollapse, { passive: true });
    }
  }

  if (el.logPinOpen) {
    el.logPinOpen.addEventListener('change', scheduleLogAutoCollapse);
  }

  el.clearLogsBtn.addEventListener('click', () => {
    scheduleLogAutoCollapse();
    apiPost('/api/logs/clear').catch((err) => alert(err.message));
  });

  el.logFilterPills.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-source]');
    if (!btn) return;
    activeLogSource = btn.dataset.source;
    for (const pill of el.logFilterPills.querySelectorAll('.pill')) {
      pill.classList.toggle('active', pill === btn);
    }
    scheduleLogAutoCollapse();
    if (latestState) renderLogs(latestState);
  });

  el.logSearch.addEventListener('input', () => {
    logSearchText = el.logSearch.value;
    scheduleLogAutoCollapse();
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

  // Start smooth Corona animation loop & live SSE connection
  startCoronaAnimation();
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
