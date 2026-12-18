// chargen UI helpers: keep the scroll position across form posts, a lightbox for images, the review keyboard,
// the new-project drop zone and the bible's "varied only" fields.
(function () {
  "use strict";

  // --- scroll position ------------------------------------------------------------------------------------
  // Buttons post a form and the server redirects back to the same page, which would start at the top again.
  // Inner scroll boxes (the shot table, the coverage sidebar) are marked data-keep-scroll and kept by their id.
  const SCROLL_KEY = "chargen-scroll";
  document.addEventListener("submit", () => {
    const inner = {};
    document.querySelectorAll("[data-keep-scroll][id]").forEach((el) => { inner[el.id] = el.scrollTop; });
    try {
      sessionStorage.setItem(SCROLL_KEY, JSON.stringify({ path: location.pathname, y: window.scrollY, inner, t: Date.now() }));
    } catch (e) { /* storage unavailable: the page simply starts at the top */ }
  }, true);
  function restoreScroll() {
    let saved = null;
    try {
      saved = JSON.parse(sessionStorage.getItem(SCROLL_KEY) || "null");
      sessionStorage.removeItem(SCROLL_KEY);
    } catch (e) { return; }
    if (!saved || saved.path !== location.pathname || Date.now() - saved.t >= 60000) return;
    Object.entries(saved.inner || {}).forEach(([id, top]) => { const el = document.getElementById(id); if (el) el.scrollTop = top; });
    window.scrollTo(0, saved.y);
  }
  document.addEventListener("DOMContentLoaded", restoreScroll);

  // --- stepper: on a narrow screen it scrolls sideways; bring the current step into view ----------------------
  document.addEventListener("DOMContentLoaded", () => {
    const nav = document.querySelector(".stepper");
    const cur = nav && nav.querySelector(".step.current");
    if (nav && cur && nav.scrollWidth > nav.clientWidth) nav.scrollLeft = cur.offsetLeft - (nav.clientWidth - cur.offsetWidth) / 2;
  });

  // --- Test page: a base model of another backend fills in that backend's training defaults ------------------
  // (another model of the same backend keeps what the page or the user put there). Before the first change the
  // previous backend is the one of the option the page selected.
  document.addEventListener("change", (ev) => {
    const select = ev.target.closest("#train-form select[name=model]");
    const opt = select && select.selectedOptions[0];
    if (!opt) return;
    const first = [...select.options].find((o) => o.defaultSelected);
    const before = select.dataset.backend || (first && first.dataset.backend);
    select.dataset.backend = opt.dataset.backend;
    if (opt.dataset.backend === before) return;
    ["epochs", "dim", "lr"].forEach((k) => { const input = select.form.elements[k]; if (input && opt.dataset[k]) input.value = opt.dataset[k]; });
  });

  // --- projects page: "Show NSFW" (per browser) --------------------------------------------------------------
  // nsfw/explicit thumbnails are blurred by CSS unless <html> has show-nsfw; base.html's <head> sets it from storage
  // before the first paint, the toggle flips it.
  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.getElementById("show-nsfw");
    if (!toggle) return;
    toggle.checked = document.documentElement.classList.contains("show-nsfw");
    toggle.addEventListener("change", () => {
      document.documentElement.classList.toggle("show-nsfw", toggle.checked);
      try { localStorage.setItem("chargen-show-nsfw", toggle.checked ? "1" : "0"); } catch (e) { /* this page view only */ }
    });
  });

  // --- copy buttons (the Civitai page) ------------------------------------------------------------------------
  // data-copy="id" copies a field or an element's content, data-copy-text a fixed text. Over plain http (the UI used
  // from another device) browsers have no navigator.clipboard, and formatted text needs a selection anyway.
  function copyFrom(el) {
    const range = document.createRange(), sel = window.getSelection(), focused = document.activeElement;
    let source = el, temp = null;
    if ("value" in el) {  // a number field cannot be selected, and the user's own selection should survive
      source = temp = document.createElement("pre");
      temp.textContent = el.value;
      temp.className = "copy-source";
      document.body.appendChild(temp);
    }
    range.selectNodeContents(source);
    sel.removeAllRanges();
    sel.addRange(range);
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    if (temp) temp.remove();
    if (ok) { sel.removeAllRanges(); if (focused && focused.focus) focused.focus(); }
    return ok;
  }
  document.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("[data-copy], [data-copy-text]");
    if (!btn) return;
    const el = btn.dataset.copy ? document.getElementById(btn.dataset.copy) : { value: btn.dataset.copyText };
    if (!el) return;
    let ok = false;
    if ("value" in el && navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(el.value); ok = true; } catch (e) { /* refused: the selection way */ }
    }
    ok = ok || copyFrom(el);
    btn.dataset.label = btn.dataset.label || btn.textContent;
    btn.textContent = ok ? "copied" : "value" in el ? "copy failed" : "press Ctrl+C";  // only the preview stays selected
    clearTimeout(btn.copyTimer);
    btn.copyTimer = setTimeout(() => { btn.textContent = btn.dataset.label; }, 1500);
  });
  // the formatted preview and the chips are made by the server: after an edit they are old until the next save. A
  // restored page (reload, back button) can come back edited without an input event.
  function syncPreviews() {
    document.querySelectorAll("[data-preview-of]").forEach((view) => {
      const field = document.getElementById(view.dataset.previewOf);
      const old = !!field && field.value !== field.defaultValue;
      view.classList.toggle("stale", old);
      view.querySelectorAll("button").forEach((b) => { b.disabled = old; b.title = old ? "save to update" : "copy"; });
      const btn = view.id && document.querySelector(`[data-copy="${view.id}"]`);
      if (!btn) return;
      btn.dataset.label = btn.dataset.label || btn.textContent;
      btn.disabled = old;
      btn.textContent = old ? "save to update" : btn.dataset.label;
    });
  }
  document.addEventListener("input", (ev) => { if (ev.target.id && document.querySelector(`[data-preview-of="${ev.target.id}"]`)) syncPreviews(); });
  window.addEventListener("pageshow", syncPreviews);

  // --- the LoRA page: test images for the selected ones ----------------------------------------------------
  function countPicked() {
    const button = document.getElementById("test-picked");
    if (!button) return;
    const n = document.querySelectorAll(".test-pick:checked").length;
    button.disabled = !n;
    button.textContent = n ? `Test the ${n} selected (up to ${2 * n} images)` : "Test the selected";
  }
  document.addEventListener("change", (ev) => { if (ev.target.matches(".test-pick")) countPicked(); });
  window.addEventListener("pageshow", countPicked);

  // --- character designer ---------------------------------------------------------------------------------
  // Every change answers with the page as it is then, and htmx swaps the workspace. Changes can overlap, and the user
  // types on meanwhile: an answer is not swapped in while another change is on its way (it may not know of it, and
  // the waiting form would be gone); the workspace is fetched once when all are done. Nor while a button is held down:
  // saving the field the user just left must not replace the button under the mouse, its click would be lost.
  const changes = new Map();  // xhr -> the tag field it was sent from and its text
  let outdated = false, refusal = "", kept = null, pressed = false;
  const workspace = () => document.getElementById("workspace");
  const tagField = (form) => (form.matches(".trait-add") ? form.elements.tag : form.matches("#chat-form") ? form.elements.text : null);
  const attachedImage = () => (document.querySelector("#chat-attached input") || {}).value;
  const isChange = (ev) => !!workspace() && ev.detail.requestConfig && ev.detail.requestConfig.verb === "post";

  function say(text) {
    const notes = document.getElementById("design-notes");
    if (!notes || !text) return;
    const note = document.getElementById("refusal") || document.createElement("div");
    note.className = "callout bad";
    note.id = "refusal";
    note.textContent = text;
    notes.prepend(note);
  }
  async function catchUp() {
    if (!outdated || changes.size || pressed || !workspace()) return;
    outdated = false;
    const why = refusal;
    refusal = "";
    const old = workspace();
    try {
      await window.htmx.ajax("GET", workspace().dataset.url, { target: "#workspace", select: "#workspace", swap: "outerHTML settle:0ms" });
    } catch (e) { /* no answer: tried again */ }
    if (workspace() === old && !outdated) {  // the page still shows the old state
      outdated = true;
      setTimeout(catchUp, 2000);
    }
    if (outdated) refusal = refusal || why;  // something else came in between: said after the next time
    else say(why);
  }
  let releaseTimer = 0;
  function hold() {
    pressed = true;
    clearTimeout(releaseTimer);
    releaseTimer = setTimeout(letGo, 3000);  // a release the page never hears of
  }
  function letGo() { clearTimeout(releaseTimer); pressed = false; catchUp(); }
  const letGoSoon = () => { if (pressed) setTimeout(letGo, 0); };  // the click comes right after the release
  document.addEventListener("pointerdown", (ev) => { if (workspace() && !ev.target.closest("select")) hold(); }, true);
  document.addEventListener("keydown", (ev) => { if (ev.key === " " && workspace() && ev.target.closest("button, summary")) hold(); }, true);
  ["pointerup", "pointercancel", "keyup"].forEach((e) => document.addEventListener(e, letGoSoon, true));

  document.addEventListener("submit", (ev) => {  // a second tag while the first is being added: sent after it
    const field = workspace() && tagField(ev.target);
    if (!field || ![...changes.values()].some((c) => c.field === field)) return;
    ev.preventDefault();
    ev.stopPropagation();
    if (field.id === "chat-text") return;  // one message at a time
    if (field.value.trim() && !/,\s*$/.test(field.value)) field.value += ", ";
    field.dataset.waiting = "1";
  }, true);
  document.addEventListener("htmx:beforeRequest", (ev) => {
    if (!isChange(ev)) return;
    const field = tagField(ev.detail.elt);
    changes.set(ev.detail.xhr, { field, text: field && field.value, image: attachedImage() });
    if (field) field.value = "";  // free for the next tag
  });
  document.addEventListener("htmx:beforeSwap", (ev) => {
    const d = ev.detail, html = (d.xhr.getResponseHeader("Content-Type") || "").startsWith("text/html");
    if (!workspace()) return;
    if (d.xhr.status === 409 && html) { d.shouldSwap = true; d.isError = false; }  // a refusal: the page says why
    const own = changes.get(d.xhr), others = changes.size - (own ? 1 : 0);
    if (own && d.xhr.status === 409) {
      if (own.field && !own.field.value) own.field.value = own.text;
      else if (own.field && own.field.id === "chat-text") own.field.value = `${own.text}\n${own.field.value}`;
      const note = new DOMParser().parseFromString(d.xhr.responseText, "text/html").getElementById("refusal");
      refusal = note ? note.textContent : "";
    }
    const whole = d.target.id === "workspace";
    const waiting = !!document.querySelector(".trait-add [data-waiting]");
    if ((own || whole) && (others || waiting || pressed || (own && outdated))) { d.shouldSwap = false; outdated = true; return; }
    if (pressed && ["design-images", "chat-log"].includes(d.target.id)) { d.shouldSwap = false; return; }  // the next poll is soon
    const at = document.activeElement, log = document.getElementById("chat-log");
    if (d.target.id === "chat-log") {  // nothing new: a selection or the focus in the log stays
      const now = new DOMParser().parseFromString(d.xhr.responseText, "text/html").getElementById("chat-log");
      if (now && now.dataset.last === log.dataset.last && now.textContent === log.textContent) { d.shouldSwap = false; return; }
    }
    kept = { at: at && at.id && at.closest("#workspace") ? at : null, log: log && { top: log.scrollTop, last: log.dataset.last }, open: [...document.querySelectorAll("#workspace details[id][open]")].map((x) => x.id),
             picked: [...document.querySelectorAll(".compare-pick:checked")].map((x) => x.id),
             typed: whole && at && at.id && at.matches("#workspace :is(textarea, input[type=number], input.mono)")
                    && at.value !== at.defaultValue ? { id: at.id, text: at.value } : null };
  });
  function restoreKept() {
    if (!kept || !workspace()) return;
    kept.open.forEach((id) => { const x = document.getElementById(id); if (x) x.open = true; });
    kept.picked.forEach((id) => { const x = document.getElementById(id); if (x) x.checked = true; });
    const compare = document.getElementById("compare");
    if (compare) compare.hidden = kept.picked.filter((id) => document.getElementById(id)).length !== 2;
    const log = document.getElementById("chat-log");
    if (log && kept.log) log.scrollTop = kept.log.last === log.dataset.last ? kept.log.top : log.scrollHeight;
    const field = kept.typed && document.getElementById(kept.typed.id);
    if (field) {
      field.value = kept.typed.text;
      // the browser does not count this as an edit, so leaving the field would not save it
      let saved = false;
      field.addEventListener("change", () => { saved = true; }, { once: true });
      field.addEventListener("blur", () => {
        if (!saved && field.isConnected) field.dispatchEvent(new Event("change", { bubbles: true }));
      }, { once: true });
    }
    kept.typed = null;
    // htmx puts the cursor back into new fields, but a kept one (hx-preserve) lost it on its way
    if (kept.at && kept.at.isConnected && document.activeElement === document.body) kept.at.focus({ preventScroll: true });
  }
  document.addEventListener("htmx:oobAfterSwap", restoreKept);
  document.addEventListener("htmx:afterSwap", (ev) => {
    restoreKept();
    if (ev.target.id === "chat-log" && !ev.target.hasAttribute("hx-trigger")) {  // answered: the design may have changed
      outdated = true;
      catchUp();
    }
    const search = document.getElementById("design-lora-search");
    if (ev.target.id === "workspace" && search && search.value.trim()) window.htmx.trigger(search, "refresh");  // "in use"
  });
  document.addEventListener("htmx:afterRequest", (ev) => {
    const xhr = ev.detail.xhr, own = changes.get(xhr);
    if (!changes.delete(xhr)) return;
    const refused = xhr.status === 409 && (xhr.getResponseHeader("Content-Type") || "").startsWith("text/html");
    if (!refused && (xhr.status < 200 || xhr.status >= 400)) {  // not saved: nothing typed gets lost
      if (own.field) own.field.value = [own.text, own.field.value].filter((t) => t.trim()).join(own.field.id === "chat-text" ? "\n" : ", ");
      let why = "";
      try { why = JSON.parse(xhr.responseText).detail; } catch (e) { /* no reason given */ }
      refusal = `not saved: ${typeof why === "string" && why ? why : xhr.status ? `error ${xhr.status}` : "chargen does not answer"}`;
      document.querySelectorAll(".trait-add [data-waiting]").forEach((f) => { delete f.dataset.waiting; });
      if (!outdated) { say(refusal); refusal = ""; }
    } else if (!refused && own.field && own.field.id === "chat-text" && own.image === attachedImage()) document.getElementById("chat-attached").replaceChildren();
    const next = document.querySelector(".trait-add [data-waiting]");
    if (next && ![...changes.values()].some((c) => c.field === next)) {
      delete next.dataset.waiting;
      next.form.requestSubmit();
    } else catchUp();
  });
  // the chat: Enter sends; an image can go with the message; the newest message is in view
  document.addEventListener("keydown", (ev) => {
    if (ev.target.id !== "chat-text" || ev.key !== "Enter" || ev.shiftKey || ev.isComposing) return;
    ev.preventDefault();
    const form = ev.target.form;
    if (ev.target.value.trim() && !form.querySelector("button.primary").disabled) form.requestSubmit();
  });
  document.addEventListener("click", (ev) => {
    const show = ev.target.closest("[data-show-ai]"), attached = document.getElementById("chat-attached");
    if (attached && ev.target.closest("#chat-attached button")) attached.replaceChildren();
    if (!show) return;
    const id = document.createElement("input"), box = document.createElement("div"), drop = document.createElement("button");
    const of = show.closest("figure"), img = of.querySelector("img").cloneNode();
    id.type = "hidden"; id.name = "image"; id.value = show.dataset.showAi;
    img.className = "";
    box.className = of.classList.contains("nsfw") ? "chat-image nsfw" : "chat-image";
    box.append(img);
    drop.type = "button"; drop.className = "ghost sm"; drop.textContent = "remove";
    attached.replaceChildren(id, box, "goes with the next message", drop);
    document.getElementById("chat-text").focus();
  });
  document.addEventListener("DOMContentLoaded", () => {
    const log = document.getElementById("chat-log");
    if (log) log.scrollTop = log.scrollHeight;
  });
  // two images side by side
  const picks = () => [...document.querySelectorAll(".compare-pick:checked")];
  document.addEventListener("change", (ev) => {
    if (!ev.target.matches(".compare-pick")) return;
    if (picks().length > 2) picks().find((p) => p !== ev.target).checked = false;
    document.getElementById("compare").hidden = picks().length !== 2;
  });
  document.addEventListener("click", (ev) => {
    if (!ev.target.closest("#compare")) return;
    const view = document.getElementById("compare-view");
    view.querySelector(".compare-pair").replaceChildren(...picks().map((p) => {
      const img = document.createElement("img"), of = p.closest("figure").querySelector("img");
      img.src = of.src;
      img.alt = of.alt;
      return img;
    }));
    view.showModal();
  });

  // --- lightbox -------------------------------------------------------------------------------------------
  // Click any img.zoomable to see it large. The candidate's own buttons (approve / pick) are copied into the
  // lightbox, so an image can be judged and approved at full size. Arrow keys step through the page's images.
  let currentSrc = null;
  const box = () => document.getElementById("lightbox");
  const zoomables = () => Array.from(document.querySelectorAll("img.zoomable"));
  window.chargenLightboxOpen = () => { const b = box(); return !!b && !b.hidden; };

  function show(img) {
    const b = box();
    if (!b || !img) return;
    currentSrc = img.getAttribute("src");
    b.querySelector("img").src = currentSrc;
    b.querySelector("figcaption").textContent = img.dataset.caption || img.alt || "";
    const actions = b.querySelector(".lb-actions");
    actions.replaceChildren();
    const fig = img.closest("figure");
    if (fig) {
      fig.querySelectorAll("form").forEach((f) => actions.appendChild(f.cloneNode(true)));
      fig.querySelectorAll(".mismatch").forEach((w) => actions.appendChild(w.cloneNode(true)));
    }
    b.hidden = false;
  }

  // a blurred image is shown large only when it is clicked: the arrows skip it, or stay beside it when they start on one
  const blurred = (el) => !!el.closest(".nsfw") && !document.documentElement.classList.contains("show-nsfw");

  function step(delta) {
    // polling may have replaced the DOM: find the current image again by its src
    const here = zoomables().find((el) => el.getAttribute("src") === currentSrc);
    const all = here && blurred(here) ? zoomables().filter((el) => el.closest(".nsfw") === here.closest(".nsfw"))
      : zoomables().filter((el) => el === here || !blurred(el));
    const i = all.findIndex((el) => el.getAttribute("src") === currentSrc);
    if (i >= 0 && all.length) show(all[(i + delta + all.length) % all.length]);
  }

  function close() { const b = box(); if (b) b.hidden = true; currentSrc = null; }

  document.addEventListener("click", (e) => {
    const img = e.target.closest("img.zoomable");
    if (img && !img.closest("#lightbox")) { e.preventDefault(); show(img); return; }
    if (window.chargenLightboxOpen() && (e.target.id === "lightbox" || e.target.closest(".lb-close"))) close();
  });
  document.addEventListener("keydown", (e) => {
    if (!window.chargenLightboxOpen()) return;
    if (e.key === "Escape") { close(); e.preventDefault(); }
    else if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
  });

  // --- review keyboard ------------------------------------------------------------------------------------
  // The row under the pointer is the keyboard target (marked .kbd-target); null outside the gallery, so a key
  // press never acts on a remembered row. Rows are found again by data-shot because polling replaces them.
  let current = null;
  function markTarget() {
    document.querySelectorAll(".row.kbd-target").forEach((r) => {
      if (r.dataset.shot !== current) r.classList.remove("kbd-target");
    });
    const row = current && document.querySelector(`.row[data-shot="${current}"]`);
    if (row) row.classList.add("kbd-target");
  }
  document.addEventListener("mouseover", (e) => {
    const r = e.target.closest(".row[data-shot]");
    const next = r ? r.dataset.shot : null;
    if (next !== current) { current = next; markTarget(); }
  });
  document.addEventListener("htmx:afterSwap", markTarget);
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;  // Ctrl+R reloads, Ctrl+1 switches tabs
    if (window.chargenLightboxOpen()) return;  // the lightbox has the keyboard
    if (!current || e.target.matches("input, textarea, select")) return;
    const row = document.querySelector(`.row[data-shot="${current}"]`);
    const btn = row && row.querySelector(`[data-key="${e.key}"]`);
    if (btn) { e.preventDefault(); btn.click(); }
  });

  // --- new-project drop zone ------------------------------------------------------------------------------
  const MAX_REFS = 5;  // concept projects take 1-5 references (store.create_concept)
  const MAX_IMPORT = 300;  // an imported dataset (app.MAX_IMPORT)
  function kindOf(zone) {
    const on = zone.closest("form")?.querySelector('input[name="kind"]:checked');
    return on ? on.value : "character";
  }
  function importing(zone) {
    return zone.closest("form")?.querySelector('input[name="source"]:checked')?.value === "import";
  }
  // Keep only what the chosen kind takes: the first image for a character, up to five for a concept, every image
  // (up to MAX_IMPORT) of an imported dataset.
  // some image types (webp, avif on Windows) arrive without a MIME type: fall back to the extension
  const isImage = (f) => f.type ? f.type.startsWith("image/") : /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(f.name);
  const chosen = new WeakMap();  // per zone, every image last chosen or dropped: a switch of kind or source re-slices
  function keep(zone, files) {
    const input = zone.querySelector("input[type=file]");
    const images = Array.from(files).filter(isImage);
    chosen.set(zone, images);
    const kept = images.slice(0, importing(zone) ? MAX_IMPORT : kindOf(zone) === "character" ? 1 : MAX_REFS);
    const dt = new DataTransfer();
    kept.forEach((f) => dt.items.add(f));
    input.files = dt.files;
    preview(zone, kept[0], kept.length, images.length - kept.length);
  }
  function syncKind(form) {
    const zone = form.querySelector(".dropzone");
    if (!zone) return;
    const kind = kindOf(zone), imp = importing(zone);
    zone.querySelector('[data-kind-text="character"]').hidden = imp || kind !== "character";
    zone.querySelector('[data-kind-text="concept"]').hidden = imp || kind === "character";
    zone.querySelector('[data-kind-text="import"]').hidden = !imp;
    zone.querySelector(".dz-kind").textContent = kind;
    const input = zone.querySelector("input[type=file]");
    if (chosen.has(zone)) keep(zone, chosen.get(zone));
    else if (input.files.length) keep(zone, input.files);
  }
  function preview(zone, file, count = 1, cut = 0) {
    const img = zone.querySelector(".dz-preview");
    const name = zone.querySelector(".dz-name");
    const text = zone.querySelector(".dz-text");
    const icon = zone.querySelector(".dz-icon");
    if (img.src) URL.revokeObjectURL(img.src);
    const has = !!file;
    if (has) img.src = URL.createObjectURL(file); else img.removeAttribute("src");
    img.hidden = !has; name.hidden = !has; text.hidden = has;
    if (icon) icon.toggleAttribute("hidden", has);  // an <svg> has no .hidden property
    name.textContent = !has ? "" : (count > 1 ? `${file.name} + ${count - 1} more` : file.name)
      + (cut ? ` (${cut} not used: this kind takes ${count})` : "");
  }
  document.addEventListener("change", (e) => {
    const zone = e.target.closest(".dropzone");
    if (zone && e.target.type === "file") keep(zone, e.target.files);
    if ((e.target.name === "kind" || e.target.name === "source") && e.target.closest("form")) syncKind(e.target.closest("form"));
  });
  // a restored page (back button) may come back with "outfit" checked: match the drop zone's text to it
  window.addEventListener("pageshow", () => document.querySelectorAll(".dropzone").forEach((z) => {
    const form = z.closest("form");
    if (form) syncKind(form);
  }));
  ["dragenter", "dragover"].forEach((t) => document.addEventListener(t, (e) => {
    if (!document.querySelector(".dropzone")) return;
    e.preventDefault();  // a drop that misses the zone must not open the file and lose the form
    const zone = e.target.closest && e.target.closest(".dropzone");
    if (zone) zone.classList.add("over");
  }));
  ["dragleave", "drop"].forEach((t) => document.addEventListener(t, (e) => {
    if (!document.querySelector(".dropzone")) return;
    if (t === "drop") e.preventDefault();
    const zone = e.target.closest && e.target.closest(".dropzone");
    if (!zone) return;
    if (t === "dragleave" && zone.contains(e.relatedTarget)) return;
    zone.classList.remove("over");
    if (t !== "drop") return;
    if (Array.from(e.dataTransfer.files).some(isImage)) keep(zone, e.dataTransfer.files);
  }));

  // --- translate page: search the LoRA list; the project name follows the picked file until it is typed ---------
  document.addEventListener("input", (e) => {
    if (e.target.id !== "lora-search") return;
    const words = e.target.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    document.querySelectorAll(".lora-row").forEach((row) => {
      const on = words.every((w) => row.dataset.search.includes(w));
      row.hidden = !on && !row.querySelector("input").checked;  // the picked one stays in sight
      shown += on;
    });
    document.getElementById("lora-none").hidden = shown > 0;
  });
  function showPicked() {
    const el = document.getElementById("lora-picked");
    const on = document.querySelector("#translate input[name=file]:checked");
    if (el) el.textContent = on ? `From ${on.dataset.stem}` : "No LoRA picked yet.";
  }
  window.addEventListener("pageshow", showPicked);  // a restored page may come back with one picked
  document.addEventListener("change", (e) => {
    const form = e.target.closest("#translate");
    if (!form || e.target.name !== "file") return;
    showPicked();
    const name = form.elements.name;
    if (name.value && name.value !== form.dataset.auto) return;  // typed by the user
    name.value = e.target.dataset.stem.replace(/[^A-Za-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40);
    form.dataset.auto = name.value;
  });
  // Enter in the search box must not create a project
  document.addEventListener("keydown", (e) => { if (e.target.id === "lora-search" && e.key === "Enter") e.preventDefault(); });

  // --- concept bible: "also seen" chips toggle a tag in the concept-tags field ------------------------------
  const splitTags = (text) => text.split(",").map((t) => t.trim()).filter(Boolean);
  function syncPicks() {
    document.querySelectorAll("[data-add-tag]").forEach((chip) => {
      const field = document.getElementById(chip.dataset.tagTarget);
      if (!field) return;
      const on = splitTags(field.value).includes(chip.dataset.addTag);
      chip.classList.toggle("on", on);
      chip.setAttribute("aria-pressed", on);
    });
  }
  document.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-add-tag]");
    if (!chip) return;
    const field = document.getElementById(chip.dataset.tagTarget);
    const tags = splitTags(field.value);
    const tag = chip.dataset.addTag;
    field.value = (tags.includes(tag) ? tags.filter((t) => t !== tag) : [...tags, tag]).join(", ");
    syncPicks();
  });
  document.addEventListener("input", (e) => { if (e.target.id === "concept_tags") syncPicks(); });
  document.addEventListener("DOMContentLoaded", syncPicks);
  document.addEventListener("htmx:afterSwap", syncPicks);

  // --- concept bible: texts that depend on the "Mannequin sheet" box follow it before a save -----------------
  // (data-mannequins-on / data-mannequins-off; the box's own onchange disables the depth-panel inputs)
  function syncMannequinTexts() {
    const box = document.querySelector("#bible input[type=checkbox][name=mannequins]");
    if (!box) return;
    document.querySelectorAll("[data-mannequins-on]").forEach((el) => {
      el.textContent = box.checked ? el.dataset.mannequinsOn : el.dataset.mannequinsOff;
    });
  }
  document.addEventListener("change", (e) => { if (e.target.name === "mannequins") syncMannequinTexts(); });
  document.addEventListener("DOMContentLoaded", syncMannequinTexts);
  window.addEventListener("pageshow", syncMannequinTexts);  // a restored page may come back with the box changed
  document.addEventListener("htmx:afterSwap", syncMannequinTexts);

  // --- fields that only matter for one choice (bible: alternate outfits / styles when "varied") ------------
  function syncAlts() {
    document.querySelectorAll("[data-alt-for]").forEach((el) => {
      const on = document.querySelector(`input[name="${el.dataset.altFor}"]:checked`);
      el.classList.toggle("dim", !on || !(el.dataset.altWhen || "").split(" ").includes(on.value));  // a list: "men both"
    });
  }
  document.addEventListener("change", (e) => { if (e.target.type === "radio") syncAlts(); });
  document.addEventListener("DOMContentLoaded", syncAlts);
  document.addEventListener("htmx:afterSwap", syncAlts);  // the bible form arrives by poll after analysis

  // --- scenes: drag a box to move it, its corner handle to resize; values go to hidden inputs (canvas px) -----
  // The people's boxes are checked as they move, like scenes.box_problems: red when one (almost) contains
  // another (overlapping boxes add their LoRAs), amber when they overlap a lot. The server checks again on save.
  function sceneBox(el) {
    return document.querySelector(`input[name="${el.dataset.input}"]`).value.split(",").map(Number);
  }
  function checkSceneBoxes(canvas) {
    const people = [...canvas.querySelectorAll(".scene-box.person")];
    const boxes = people.map(sceneBox);
    const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);
    const overlap = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
                              Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const state = people.map(() => "");
    boxes.forEach((a, i) => boxes.forEach((b, j) => {
      if (j <= i) return;
      const small = Math.min(area(a), area(b)), o = overlap(a, b);
      const s = o > 0.6 * small ? "bad" : o > small / 3 ? "warn" : "";
      [i, j].forEach((k) => { if (s === "bad" || (s && !state[k])) state[k] = s; });
    }));
    people.forEach((el, k) => { el.classList.toggle("bad", state[k] === "bad"); el.classList.toggle("warn", state[k] === "warn"); });
    const blocked = state.includes("bad");  // Render follows the boxes as they move; the server checks again
    document.querySelectorAll(".scene-render").forEach((b) => {
      b.disabled = blocked;
      b.title = blocked ? "fix the boxes first" : "";
    });
  }
  document.addEventListener("pointerdown", (ev) => {
    const box = ev.target.closest(".scene-box");
    const canvas = box && box.closest(".scene-canvas");
    if (!canvas || ev.button !== 0 || box.classList.contains("dragging")) return;  // one pointer per box
    ev.preventDefault();
    const resize = ev.target.classList.contains("scene-handle");
    const r = canvas.getBoundingClientRect();
    const W = +canvas.dataset.w, H = +canvas.dataset.h, sx = W / r.width, sy = H / r.height;
    const input = document.querySelector(`input[name="${box.dataset.input}"]`);
    const start = { x: ev.clientX, y: ev.clientY, b: sceneBox(box) };
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const snap = (v) => Math.round(v / 16) * 16;
    const id = ev.pointerId;
    box.setPointerCapture(id);  // the drag keeps its pointer even outside the canvas or the window
    box.classList.add("dragging");
    const end = () => {
      box.classList.remove("dragging");
      box.removeEventListener("pointermove", move);
      ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => box.removeEventListener(t, end));
    };
    const move = (e) => {
      if (e.pointerId !== id) return;
      if (!(e.buttons & 1)) return end();  // the release was missed (focus lost mid-drag)
      const dx = snap((e.clientX - start.x) * sx), dy = snap((e.clientY - start.y) * sy);
      const [a, b, c, d] = start.b;
      let x0 = a, y0 = b, x1, y1;
      if (resize) { x1 = clamp(c + dx, Math.min(a + 32, W), W); y1 = clamp(d + dy, Math.min(b + 32, H), H); }
      else {
        const w = c - a, h = d - b;
        x0 = clamp(a + dx, 0, W - w); y0 = clamp(b + dy, 0, H - h); x1 = x0 + w; y1 = y0 + h;
      }
      Object.assign(box.style, { left: `${100 * x0 / W}%`, top: `${100 * y0 / H}%`,
                                 width: `${100 * (x1 - x0) / W}%`, height: `${100 * (y1 - y0) / H}%` });
      input.value = `${x0},${y0},${x1},${y1}`;
      checkSceneBoxes(canvas);
    };
    box.addEventListener("pointermove", move);
    ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => box.addEventListener(t, end));
  });
  document.addEventListener("DOMContentLoaded", () => document.querySelectorAll(".scene-canvas").forEach(checkSceneBoxes));
})();
