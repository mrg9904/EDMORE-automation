// The Twin owns the JEOL panels, the live screen and the readouts.
// Only the preview and the narration controls below belong to the demo.
({steps, sample}) => {
  const find = selector => document.querySelector(selector)
  const style = document.createElement("style")
  style.textContent = `
    html.skin-jeol body { padding:26px 12px 10px 310px; font-family:"Segoe UI",sans-serif }
    .top { min-height:44px; margin-bottom:2px; gap:10px }
    .top h1 { font:600 16px "Segoe UI",sans-serif; color:#f0f0f0 }
    .top > .sub, .screen-col > #nomadPanel { display:none }
    #demoMode {color:#9ecbff; font-size:13px; white-space:nowrap}
    .screen-col { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; align-items:start }
    .screen-col > * { grid-column:1/-1 }
    .screen-col .lv-row { grid-area:2/1/3/2; min-width:0 }
    .screen-col .screen-frame { padding:0; border:1px solid #525252; border-radius:1px; background:#000; align-items:center }
    .screen-col .screen-box { width:100%!important; max-width:100%!important }
    .screen-col .lv-split { display:none }
    .screen-col #status { grid-row:5; font:13px/1.55 Consolas,monospace; color:#aaa; gap:3px 14px }
    #liveTitle,#grabTitle { display:flex; align-items:center; gap:7px; padding:6px 10px; height:32px;
      background:linear-gradient(#353535,#212121); border:1px solid #444; font-size:13px; white-space:nowrap }
    #liveTitle {grid-area:1/1/2/2}
    #liveTitle:before { content:"";width:8px;height:8px;border-radius:50%;background:#45c46e }
    #grabTitle {grid-area:1/2/2/3}
    #grabTitle span {overflow:hidden;text-overflow:ellipsis}
    #grabTitle b {margin-left:auto;color:#a2cdff;font:14px Consolas,monospace}
    #capture { grid-area:2/2/3/3; display:grid; place-items:center; border:1px solid #525252;
      background:black; color:#a5adb7; min-width:0; overflow:hidden }
    #capture img { display:block; width:100%; height:100%; min-height:0; object-fit:contain }
    #capture img,#capture span {grid-area:1/1}
    .screen-col .lv-row,#capture { width:100%; max-width:max(230px,calc(100vh - 355px)); aspect-ratio:1; justify-self:center }
    #watch {grid-row:3; background:#212121; border:1px solid #505050; padding:12px 15px;
      color:#eaeaea; font:15px/1.55 "Segoe UI",sans-serif }
    #watch header,#watch nav {display:flex;gap:10px;align-items:center;flex-wrap:wrap}
    #watch h3 {font-size:18px; color:#fff; margin:0; font-weight:600}
    #watchStep {color:#98c8ff; font:600 16px Consolas,monospace}
    #watchStatus { color:#ffd380; margin-left:auto; font-size:14px }
    #watch p {margin:7px 0 12px; overflow-wrap:anywhere}
    #watch .lines {display:grid;grid-template-columns:max-content minmax(0,1fr);gap:3px 10px;margin:8px 0;font-size:15px;line-height:1.35}
    #watch .lines b {color:#98c8ff;text-transform:uppercase;font-size:12px;letter-spacing:.5px;padding-top:2px}
    #watch .lines b:nth-of-type(2) {color:#96ddc0}
    #watch nav {gap:6px}
    #watch #watchStep {white-space:pre}
    #watch button {font-family:"Segoe UI",sans-serif!important}
    #watch nav footer {flex:1 0 100%;margin-top:2px;min-height:18px}
    #watch header {gap:6px 11px}
    #watch #watchStatus {font-size:13px}
    #capture img[hidden],#capture span[hidden] {display:none}
    #watch button.on {background:#34699a}
    #stages span {overflow-wrap:anywhere;line-height:1.15}
    #capture {min-height:0}
    .screen-col .lv-row,#capture {max-width:max(200px,calc(100vh - 390px))}
    .screen-col #status {max-height:60px;overflow:hidden}
    @media(max-width:1100px){
      html.skin-jeol body {padding-left:300px}
      #watch .lines {font-size:14px}
      #watch #watchStatus {margin-left:0}
      #stages span {font-size:11px!important}
      #watch nav button kbd {margin-left:6px}
      #watch nav button {font-size:12px}
    }
    #watch button {padding:5px 14px; font:14px "Segoe UI",sans-serif; cursor:pointer}
    #watch button:hover {filter:brightness(1.2)}
    #watch button:disabled {opacity:.55;cursor:default}
    #watch button kbd {margin-left:10px;font:13px Consolas,monospace; color:#ecf4ff}
    #watch footer {margin-left:auto;color:#b0ccef;font-size:13px}
    #stages {grid-row:4;display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:3px}
    #stages span {background:#232323; border-top:3px solid #494949; color:#a4a4a4;
      padding:6px 5px;text-align:center;font-size:13px}
    #stages .past {border-color:#36a65a; color:#b1dabe}
    #stages .now {border-color:#5da8ff; background:#1c4270;color:white}
    @media(max-height:830px),(max-width:1200px) {
      .top {min-height:34px} #watch {padding:8px 10px; font-size:14px}
      #watch h3 {font-size:16px} #watch p {margin:5px 0 8px}
      #watch button {padding:4px 8px} #stages span {font-size:12px}
      .screen-col {gap:5px} #grabTitle,#liveTitle {padding:4px 6px;font-size:12px}
      .screen-col .lv-row,#capture {max-width:max(200px,calc(100vh - 365px))}
    }
    @media(max-width:790px) {
      .screen-col {grid-template-columns:minmax(0,1fr)}
      #grabTitle {grid-area:3/1} #capture {grid-area:4/1} #watch {grid-row:5}
      #stages {grid-row:6;grid-template-columns:repeat(3,1fr)} .screen-col #status {grid-row:7}
    }
  `
  document.head.appendChild(style)
  // Hide the native gallery initially. It can be reopened from Window.
  find(".lv-acq:not([hidden]) .lv-close")?.click()
  const stage = find('#uxCol [data-group="stage"]')
  const focus = find('#uxCol [data-group="focus"]')
  if (stage && focus) focus.before(stage)
  const mode = document.createElement("span")
  mode.id = "demoMode"
  mode.textContent = "JEOL-like   ·   " + sample
  find(".top").append(mode)
  document.documentElement.lang = "en"
  document.title = "JEOL-like  |  Digital Twin  ·  " + sample
  find(".screen-col").insertAdjacentHTML("afterbegin", `
    <div id="liveTitle">Twin | Fluorescent screen</div>
    <div id="grabTitle"><span>Latest acquisition</span><b></b></div>
    <div id="capture"><span>Waiting for the first exposure</span><img hidden alt="Latest detector image"></div>
    <section id="watch" class="v-jeol" lang="en">
      <header><span id="watchStep"></span><h3>Starting the Twin</h3><span id="watchStatus"></span></header>
      <div class="lines" aria-live="polite"><b>Action</b><span id="operation">Connecting to the local simulator...</span><b>Motivation</b><span id="reason">Prepare a dedicated local microscope.</span></div>
      <nav>
        <button data-key=" ">Pause<kbd>Space</kbd></button>
        <button data-key="d">Continuous scan<kbd>D</kbd></button>
        <button data-key="f">Skip holds<kbd>F</kbd></button>
        <footer></footer>
      </nav>
    </section>
    <div id="stages"></div>`)
  const stages = steps.map(title => {
    const elem = document.createElement("span")
    elem.textContent = title
    find("#stages").append(elem)
    return elem
  })
  const image = find("#capture img")
  const buttons = Array.from(document.querySelectorAll("#watch button"))
  const send = key => {
    if (!buttons[0].disabled && typeof window.experimentKey === "function") window.experimentKey(key)
  }
  buttons.forEach(btn => btn.onclick = () => send(btn.dataset.key))
  window.experimentControls = state => {
    buttons.forEach((btn,i) => {
      const on = !![state.paused,state.continuous,state.fast][i]
      btn.classList.toggle("on",on)
      btn.setAttribute("aria-pressed",String(on))
      btn.disabled = !!state.finished
    })
    buttons[0].firstChild.textContent = state.paused ? "Resume" : "Pause"
  }
  window.experimentControls({})
  window.experimentStatus = text => { find("#watchStatus").textContent = text }
  window.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches?.("input,textarea,select")) return
    const key = e.code === "Space" ? " " : e.key.toLowerCase()
    if (![" ", "f", "d"].includes(key)) return
    e.preventDefault()
    e.stopImmediatePropagation()
    if (!e.repeat) send(key)
  }, true)
  let frames = 0
  window.showExperimentFrame = d => {
    if (d.src) {
      image.src = d.src
      image.hidden = false
      find("#capture span").hidden = true
      find("#grabTitle span").textContent = d.label
      find("#grabTitle b").textContent = "#" + String(++frames).padStart(3,"0")
    }
    find("#watch h3").textContent = d.title
    find("#watchStep").textContent = d.step + " / " + steps.length + "   #" + String(d.n).padStart(3,"0")
    find('#operation').textContent = d.action
    find('#reason').textContent = d.why

    find("#watch footer").textContent = d.extra || ""
    stages.forEach((node,i) => {
      node.className = i+1 === d.step ? "now" : i+1 < d.step ? "past" : ""
    })
  }
  window.scrollTo(0,0)
}
