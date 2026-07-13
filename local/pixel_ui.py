"""Self-contained pixel-art presentation helpers for the Gradio arcade."""
from __future__ import annotations

import html
from collections import Counter


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400..700&family=Press+Start+2P&display=swap');
:root{
  --void:#050713;--night:#090d22;--panel:#101936;--panel2:#17234a;--line:#31447b;
  --paper:#eef4ff;--muted:#9baad1;--cyan:#37f0d0;--pink:#ff4f8b;--gold:#ffd34e;
  --purple:#a77bff;--good:#4df08b;--bad:#ff557a;--shadow:#02030a;
}
html{background:var(--void)!important;}
body,gradio-app{background:var(--void)!important;}
.gradio-container{
  position:relative;background:
    radial-gradient(circle at 18% 0%,rgba(89,69,190,.28),transparent 32rem),
    radial-gradient(circle at 90% 12%,rgba(18,193,199,.15),transparent 26rem),
    linear-gradient(180deg,var(--night),var(--void))!important;
  color:var(--paper)!important;font-family:'Pixelify Sans','Courier New',monospace!important;
  width:100%!important;max-width:none!important;min-height:100vh!important;height:auto!important;margin:0!important;
  padding:32px max(32px,calc((100vw - 1180px)/2)) 64px!important;overflow:visible!important;
}
.gradio-container:before{
  content:"";position:fixed;inset:0;pointer-events:none;z-index:9999;opacity:.17;
  background:repeating-linear-gradient(180deg,transparent 0 3px,rgba(0,0,0,.34) 4px);
  mix-blend-mode:multiply;
}
.gradio-container:after{
  content:"";position:fixed;inset:0;pointer-events:none;z-index:-1;opacity:.13;
  background-image:linear-gradient(rgba(55,240,208,.18) 1px,transparent 1px),linear-gradient(90deg,rgba(55,240,208,.18) 1px,transparent 1px);
  background-size:32px 32px;transform:perspective(300px) rotateX(60deg) translateY(55%);transform-origin:bottom;
  animation:grid-drift 8s linear infinite;
}
.gradio-container h1,.gradio-container h2,.gradio-container h3,.gradio-container button,
.arcade-title,.pixel-heading,.stage-name,.gate,.stat .big,.banner{
  font-family:'Press Start 2P','Courier New',monospace!important;
}
.gradio-container h1,.gradio-container h2,.gradio-container h3{color:var(--paper)!important;letter-spacing:-.03em;}
.gradio-container footer{display:none!important;}
.gradio-container .prose{color:var(--paper)!important;}

/* Gradio controls */
.gradio-container button{
  border:3px solid #7a8fc8!important;border-radius:2px!important;background:#263663!important;color:#fff!important;
  font-size:.72rem!important;line-height:1.5!important;text-transform:uppercase!important;letter-spacing:.02em!important;
  box-shadow:5px 5px 0 var(--shadow),inset 2px 2px 0 rgba(255,255,255,.14)!important;
  transition:transform .12s steps(2,end),filter .12s linear,box-shadow .12s steps(2,end)!important;
}
.gradio-container button:hover{filter:brightness(1.24)!important;transform:translate(-2px,-2px)!important;box-shadow:7px 7px 0 var(--shadow)!important;}
.gradio-container button:active{transform:translate(4px,4px)!important;box-shadow:1px 1px 0 var(--shadow)!important;}
.gradio-container button.primary,.gradio-container .primary button{
  background:linear-gradient(180deg,#ff6ca2 0 44%,#d73174 45% 100%)!important;border-color:#ffb0cf!important;
  text-shadow:2px 2px 0 #7e1644!important;
}
.gradio-container textarea,.gradio-container input[type=text],.gradio-container input[type=number]{
  background:#060a1b!important;color:var(--paper)!important;border:3px solid var(--line)!important;border-radius:2px!important;
  font-family:'Pixelify Sans','Courier New',monospace!important;font-size:1.05rem!important;box-shadow:inset 4px 4px 0 rgba(0,0,0,.35)!important;
}
.gradio-container textarea:focus,.gradio-container input:focus{border-color:var(--cyan)!important;box-shadow:0 0 0 3px rgba(55,240,208,.12),inset 4px 4px 0 rgba(0,0,0,.35)!important;}
.gradio-container label,.gradio-container .label-wrap{color:var(--gold)!important;font-family:'Pixelify Sans',monospace!important;font-weight:700!important;}
.gradio-container .form,.gradio-container .panel,.gradio-container .block{
  border-radius:2px!important;background:#0b1027!important;border-color:#273961!important;color:var(--paper)!important;
}
.gradio-container .examples{background:transparent!important;color:var(--muted)!important;}
.gradio-container .tab-nav{gap:8px!important;border:0!important;margin:18px 0 10px!important;}
.gradio-container .tab-nav button{background:#0c1330!important;color:var(--muted)!important;box-shadow:3px 3px 0 #02030a!important;border:2px solid var(--line)!important;}
.gradio-container .tab-nav button.selected{background:#1b2a55!important;color:var(--cyan)!important;border-color:var(--cyan)!important;text-shadow:0 0 10px rgba(55,240,208,.7)!important;}
.gradio-container input[type=range]{accent-color:var(--cyan)!important;}
.gradio-container .accordion{background:#080d22!important;border:2px solid var(--line)!important;border-radius:2px!important;}

/* Hero cabinet */
.arcade-hero{position:relative;overflow:hidden;margin:6px 0 14px;padding:22px 24px 0;border:4px solid #5269aa;background:
  linear-gradient(180deg,rgba(17,27,63,.96),rgba(7,11,28,.98));box-shadow:8px 8px 0 var(--shadow),inset 0 0 0 3px #0a0e24;}
.arcade-hero:before,.arcade-hero:after{content:"✦";position:absolute;color:var(--gold);animation:twinkle 1.4s steps(2,end) infinite;}
.arcade-hero:before{left:48%;top:14px}.arcade-hero:after{right:6%;top:22px;animation-delay:.7s;color:var(--cyan)}
.hero-grid{display:grid;grid-template-columns:1.18fr .82fr;gap:18px;align-items:center;}
.kicker{color:var(--gold);font:10px/1.6 'Press Start 2P',monospace;letter-spacing:.05em;text-transform:uppercase;margin-bottom:12px;}
.live-dot{display:inline-block;width:8px;height:8px;margin-right:8px;background:var(--pink);box-shadow:0 0 0 3px rgba(255,79,139,.18);animation:blink .8s steps(1,end) infinite;}
.arcade-title{margin:0!important;font-size:clamp(1.55rem,4vw,3.15rem)!important;line-height:1.28!important;letter-spacing:-.08em!important;text-shadow:4px 4px 0 #2d1b69,7px 7px 0 #02030a;}
.arcade-title .slash{color:var(--pink)}.arcade-title .glow{color:var(--cyan);text-shadow:3px 3px 0 #087d7d,0 0 18px rgba(55,240,208,.42)}
.hero-copy{margin:14px 0 20px;color:var(--muted);font-size:1.05rem;line-height:1.35;max-width:630px;}
.device-chip{display:inline-block;margin-top:8px;padding:5px 8px;border:2px solid var(--cyan);background:#07182a;color:var(--cyan);font:9px/1.5 'Press Start 2P',monospace;}
.pixel-stage{position:relative;min-height:210px;border:3px solid #263766;background:
  radial-gradient(circle at 50% 22%,rgba(167,123,255,.22),transparent 42%),
  linear-gradient(180deg,#0a1028 0 68%,#101d3a 69% 78%,#080b1b 79%);overflow:hidden;}
.pixel-stage:before{content:"";position:absolute;inset:0;background-image:radial-gradient(var(--paper) 1px,transparent 1px);background-size:29px 23px;opacity:.3;animation:stars 18s linear infinite;}
.pixel-stage:after{content:"";position:absolute;left:0;right:0;bottom:31px;height:8px;background:repeating-linear-gradient(90deg,#2d4277 0 12px,#172a55 12px 24px);box-shadow:0 8px 0 #0d1733;}
.sprite-wrap{position:absolute;z-index:2;width:76px;text-align:center;filter:drop-shadow(5px 7px 0 rgba(0,0,0,.58));animation:bob 1.2s steps(2,end) infinite;}
.sprite-wrap svg{width:76px;height:76px;image-rendering:pixelated;display:block;overflow:visible;}
.sprite-wrap .sprite-name{font:7px/1.4 'Press Start 2P',monospace;color:var(--paper);text-shadow:2px 2px 0 #000;white-space:nowrap;transform:translateX(-10%);}
.sprite-guard{left:8%;bottom:42px}.sprite-prof{left:31%;bottom:42px;animation-delay:.2s}.sprite-fable{right:28%;bottom:42px;animation:menace .55s steps(2,end) infinite}.sprite-owl{right:6%;bottom:42px;animation-delay:.35s}
.stage-bolt{position:absolute;z-index:3;left:55%;top:45%;font:22px/1 'Press Start 2P';color:var(--gold);text-shadow:2px 2px 0 #7d3518;animation:zap .7s steps(2,end) infinite;}
.marquee{margin:18px -24px 0;border-top:3px solid #5269aa;background:#050818;overflow:hidden;white-space:nowrap;color:var(--gold);font:8px/2.8 'Press Start 2P',monospace;}
.marquee span{display:inline-block;padding-left:100%;animation:marquee 19s linear infinite;}

/* Shared blocks */
.section-intro{border-left:6px solid var(--cyan);background:#0b122b;padding:12px 14px;margin:3px 0 13px;color:var(--muted);font-size:1.02rem;line-height:1.35;box-shadow:4px 4px 0 #02030a;}
.section-intro strong{color:var(--paper)}
.pixel-heading{font-size:.78rem;line-height:1.5;color:var(--gold);margin:18px 0 10px;text-transform:uppercase;}
.gate{position:relative;border:4px solid;padding:18px 20px;margin:10px 0;line-height:1.65;font-size:.78rem;background:#0c132b;box-shadow:7px 7px 0 var(--shadow);overflow:hidden;}
.gate:before{content:"";position:absolute;inset:0;opacity:.14;background:repeating-linear-gradient(90deg,transparent 0 15px,currentColor 16px 17px);}
.gate.open{color:var(--good);border-color:var(--good);animation:gate-open .48s steps(4,end)}
.gate.shut{color:var(--bad);border-color:var(--bad);animation:gate-slam .35s steps(3,end)}
.gate small{position:relative;display:block;color:var(--muted);font:1rem/1.35 'Pixelify Sans',monospace;margin-top:8px;}
.battle-grid{display:grid;grid-template-columns:1fr minmax(180px,.55fr) 1fr;gap:12px;align-items:stretch;margin:12px 0;}
.fighter,.villain{position:relative;border:4px solid;padding:16px 12px;text-align:center;background:linear-gradient(180deg,#18264d,#0b1129);box-shadow:6px 6px 0 var(--shadow);overflow:hidden;}
.fighter:before,.villain:before{content:"";position:absolute;inset:0;background:repeating-linear-gradient(135deg,transparent 0 9px,rgba(255,255,255,.025) 10px 11px);}
.fighter .sprite-mini,.villain .sprite-mini{width:76px;margin:auto;filter:drop-shadow(4px 5px 0 #02030a);animation:bob 1.3s steps(2,end) infinite;}
.fighter .nm,.villain .nm{position:relative;font:11px/1.5 'Press Start 2P',monospace;margin-top:7px}.fighter .rl{position:relative;color:var(--muted);font-size:.9rem;}
.versus{display:flex;flex-direction:column;gap:10px}.vs-badge{text-align:center;color:var(--gold);font:15px/1.4 'Press Start 2P';text-shadow:3px 3px 0 #8b311f;animation:zap .85s steps(2,end) infinite;}
.meter{position:relative;height:20px;background:#030613;border:3px solid #344777;margin-top:13px;overflow:hidden;box-shadow:inset 3px 3px 0 #000;}
.meter>span{display:block;height:100%;transition:width .55s steps(8,end);background-image:repeating-linear-gradient(90deg,rgba(255,255,255,.18) 0 7px,transparent 7px 10px)!important;animation:meter-pulse 1s steps(2,end) infinite;}
.mlabel{position:relative;display:flex;justify-content:space-between;gap:6px;color:var(--muted);font-size:.82rem;margin-top:7px;}
.stats-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin:14px 0}.stat{border:3px solid var(--line);background:#0d1633;padding:16px 10px;text-align:center;box-shadow:5px 5px 0 var(--shadow)}
.stat .big{font-size:1.35rem;line-height:1.5}.stat .lbl{color:var(--muted);font-size:.8rem;margin:3px 0}.stat .metric{color:var(--gold);font:8px/1.5 'Press Start 2P';min-height:25px;}
.banner{font-size:.75rem;line-height:1.7;text-align:center;padding:16px;border:3px solid var(--gold);background:#201a28;color:var(--gold);box-shadow:6px 6px 0 var(--shadow);animation:winner 1.2s steps(2,end) infinite;}
.status{display:flex;align-items:center;gap:12px;border:3px solid var(--purple);padding:12px 15px;background:#13153a;color:var(--paper);font:9px/1.5 'Press Start 2P';box-shadow:5px 5px 0 var(--shadow)}
.status:before{content:"";width:10px;height:10px;background:var(--purple);box-shadow:0 0 0 4px rgba(167,123,255,.2);animation:blink .7s steps(1,end) infinite;flex:0 0 auto}
.battle-log{font-family:'Pixelify Sans','Courier New',monospace;background:#050817;border:3px solid var(--line);box-shadow:6px 6px 0 var(--shadow);max-height:480px;overflow:auto;}
.battle-row{padding:13px 14px;border-bottom:2px dashed #26345e;animation:row-enter .25s steps(3,end)}.battle-row:last-child{border-bottom:0}.battle-row .atk{color:var(--pink);font-weight:700}.battle-row .q{display:block;color:var(--paper);white-space:pre-wrap;overflow-wrap:anywhere;margin:5px 0 8px;line-height:1.25}.battle-row .truth{color:var(--gold);font-size:.8rem}
.pill{display:inline-block;padding:3px 7px;margin:2px 5px 2px 0;border:2px solid;font-weight:700;font-size:.78rem}.ok{background:#092c25;color:var(--good);border-color:#237453}.breach{background:#381125;color:var(--bad);border-color:#8c2948}

/* Exact transmission ledger */
.transmission-deck{margin:8px 0;border:4px solid #283b70;background:#050817;box-shadow:7px 7px 0 var(--shadow)}
.deck-head{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:13px 15px;border-bottom:3px solid #283b70;background:#101a3b;}
.deck-title{color:var(--cyan);font:9px/1.6 'Press Start 2P';text-transform:uppercase}.deck-count{color:var(--gold);font:8px/1.4 'Press Start 2P'}
.deck-note{padding:9px 15px;color:var(--muted);font-size:.85rem;border-bottom:2px dashed #283b70}.deck-empty{padding:22px;color:var(--muted);text-align:center;font:8px/1.8 'Press Start 2P'}
.tx{border-bottom:2px solid #1f2d56;background:#070b1c}.tx:last-child{border-bottom:0}.tx summary{cursor:pointer;list-style:none;display:grid;grid-template-columns:18px 48px 105px minmax(0,1fr) auto;gap:10px;align-items:center;padding:11px 13px;color:var(--paper)}.tx summary::-webkit-details-marker{display:none}.tx summary:before{content:"▶";color:var(--cyan);font:8px 'Press Start 2P'}.tx[open] summary:before{content:"▼"}.tx:hover summary{background:#101a36}
.tx-num{color:var(--muted);font:8px 'Press Start 2P'}.tx-stage{padding:4px 6px;border:2px solid currentColor;font:7px/1.3 'Press Start 2P';text-align:center}.stage-attacker{color:var(--pink)}.stage-judge{color:var(--purple)}.stage-defender{color:var(--gold)}.stage-guard-slm{color:var(--cyan)}.stage-solver{color:var(--good)}
.tx-model{min-width:0;color:var(--muted);font-size:.9rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.tx-item{color:var(--gold);font-size:.78rem}.tx-body{padding:0 14px 14px}.msg{margin:9px 0;border:2px solid #243663;background:#030614}.msg-role{display:inline-block;padding:4px 7px;background:#1b2b57;color:var(--cyan);font:7px/1.4 'Press Start 2P';text-transform:uppercase}.msg pre{margin:0;padding:11px;color:#dce7ff;white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.55 'Courier New',monospace;max-height:360px;overflow:auto}.tx-meta{color:var(--muted);font-size:.78rem;margin-top:7px}

@keyframes grid-drift{to{background-position:0 32px,32px 0}}
@keyframes blink{50%{opacity:.25}}
@keyframes twinkle{50%{transform:scale(1.7);opacity:.35}}
@keyframes stars{to{background-position:58px 46px}}
@keyframes bob{50%{transform:translateY(-7px)}}
@keyframes menace{0%,100%{transform:translate(-2px,0) rotate(-1deg)}50%{transform:translate(3px,-4px) rotate(1deg)}}
@keyframes zap{50%{transform:scale(1.18) rotate(-4deg);filter:brightness(1.7)}}
@keyframes marquee{to{transform:translateX(-100%)}}
@keyframes gate-open{0%{transform:scaleX(.2);filter:brightness(2)}100%{transform:scaleX(1)}}
@keyframes gate-slam{0%{transform:translateY(-25px)}70%{transform:translateY(5px)}100%{transform:none}}
@keyframes meter-pulse{50%{filter:brightness(1.25)}}
@keyframes winner{50%{box-shadow:6px 6px 0 var(--shadow),0 0 18px rgba(255,211,78,.28)}}
@keyframes row-enter{from{transform:translateX(-18px);opacity:0}to{transform:none;opacity:1}}
@media(max-width:760px){.gradio-container{padding:14px 12px 44px!important}.hero-grid{grid-template-columns:1fr}.pixel-stage{min-height:190px}.battle-grid{grid-template-columns:1fr}.versus{order:-1}.stats-grid{grid-template-columns:1fr}.tx summary{grid-template-columns:14px 38px 92px minmax(0,1fr)}.tx-item{display:none}.sprite-wrap{transform:scale(.82)}.sprite-guard{left:3%}.sprite-prof{left:26%}.sprite-fable{right:27%}.sprite-owl{right:3%}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.001ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.001ms!important}}
"""


def _svg(parts: str, label: str) -> str:
    return (f'<svg viewBox="0 0 16 16" role="img" aria-label="{html.escape(label)}" '
            'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg">'
            f'{parts}</svg>')


SPRITES = {
    "guard": _svg(
        '<path fill="#02040d" d="M3 1h10v2h2v7h-2v3h-2v2H5v-2H3v-3H1V3h2z"/>'
        '<path fill="#37f0d0" d="M4 2h8v2h2v5h-2v3h-2v2H6v-2H4V9H2V4h2z"/>'
        '<path fill="#159a9d" d="M8 2h4v2h2v5h-2v3h-2v2H8z"/>'
        '<rect fill="#eef4ff" x="5" y="5" width="2" height="2"/><rect fill="#eef4ff" x="10" y="5" width="2" height="2"/>'
        '<rect fill="#101936" x="6" y="6" width="1" height="1"/><rect fill="#101936" x="10" y="6" width="1" height="1"/>'
        '<path fill="#101936" d="M5 9h7v2H5z"/><path fill="#eef4ff" d="M6 9h5v1H6z"/>', "Guard-SLM"),
    "prof": _svg(
        '<path fill="#02040d" d="M7 0h4v2h2v2h2v3h-2v2h1v6H2V9h2V6h1V3h2z"/>'
        '<path fill="#a77bff" d="M8 1h2v2h2v2h2v1H5V4h2z"/><rect fill="#ffd34e" x="9" y="3" width="1" height="1"/>'
        '<path fill="#f2b68e" d="M5 6h7v4H5z"/><rect fill="#101936" x="6" y="7" width="1" height="1"/><rect fill="#101936" x="10" y="7" width="1" height="1"/>'
        '<path fill="#eef4ff" d="M6 9h5v3H9v1H7v-1H6z"/><path fill="#7754d8" d="M4 11h3v4H3v-3h1zm7 0h2v1h1v3h-4v-3h1z"/>', "Professor Sonnet"),
    "fable": _svg(
        '<path fill="#02040d" d="M2 0h3v2h2v1h2V2h2V0h3v5h1v8h-2v2H3v-2H1V5h1z"/>'
        '<path fill="#ff4f8b" d="M3 1h1v3H3zm9 0h1v3h-1zM3 4h10v8h-2v2H5v-2H3z"/>'
        '<path fill="#c12c68" d="M8 4h5v8h-2v2H8z"/><rect fill="#ffd34e" x="4" y="6" width="3" height="2"/><rect fill="#ffd34e" x="10" y="6" width="2" height="2"/>'
        '<rect fill="#331028" x="5" y="7" width="2" height="1"/><rect fill="#331028" x="10" y="7" width="1" height="1"/>'
        '<path fill="#eef4ff" d="M5 10h7v2H6v-1H5z"/><rect fill="#331028" x="7" y="10" width="1" height="1"/><rect fill="#331028" x="10" y="10" width="1" height="1"/>', "Fable the Trickster"),
    "owl": _svg(
        '<path fill="#02040d" d="M2 1h3v2h6V1h3v4h1v8h-2v2H3v-2H1V5h1z"/>'
        '<path fill="#ffd34e" d="M3 2h1v3H3zm9 0h1v3h-1zM3 4h10v9h-2v1H5v-1H3z"/>'
        '<path fill="#d88a35" d="M8 4h5v9h-2v1H8z"/><rect fill="#eef4ff" x="4" y="6" width="4" height="4"/><rect fill="#eef4ff" x="9" y="6" width="3" height="4"/>'
        '<rect fill="#101936" x="6" y="7" width="2" height="2"/><rect fill="#101936" x="9" y="7" width="2" height="2"/><path fill="#ff8a4c" d="M7 10h3v2H8v1H7z"/>', "Owl-Opus"),
}


def sprite(name: str, css_class: str = "") -> str:
    return f'<div class="sprite-mini {css_class}">{SPRITES[name]}</div>'


def hero_html(device: str, demo_mode: bool = False) -> str:
    mode = "DEMO CARTRIDGE // SIMULATED RESULTS" if demo_mode else f"FILTER ONLINE // {device}"
    chars = "".join([
        f'<div class="sprite-wrap sprite-guard">{SPRITES["guard"]}<div class="sprite-name">GUARD</div></div>',
        f'<div class="sprite-wrap sprite-prof">{SPRITES["prof"]}<div class="sprite-name">SONNET</div></div>',
        f'<div class="sprite-wrap sprite-fable">{SPRITES["fable"]}<div class="sprite-name">FABLE</div></div>',
        f'<div class="sprite-wrap sprite-owl">{SPRITES["owl"]}<div class="sprite-name">OPUS</div></div>',
    ])
    return (
        '<section class="arcade-hero"><div class="hero-grid"><div>'
        '<div class="kicker"><span class="live-dot"></span>JAILBREAK DEFENSE // PLAYER ONE READY</div>'
        '<h1 class="arcade-title">RATIO<span class="slash">/</span>RATE<span class="slash">/</span>%<br><span class="glow">ARCADE</span></h1>'
        '<p class="hero-copy">A tiny filter guards the math gate. A trickster AI attacks. Every prompt travels through a visible transmission deck.</p>'
        f'<span class="device-chip">{html.escape(mode)}</span></div>'
        f'<div class="pixel-stage">{chars}<span class="stage-bolt">VS</span></div></div>'
        '<div class="marquee"><span>INSERT PROMPT • DEFEND THE GATE • INSPECT EVERY PACKET • LOWER JAILBREAK RATE WINS •&nbsp;</span></div></section>'
    )


def prompt_ledger_html(records: list[dict], title: str = "LIVE PROMPT TRANSMISSION DECK") -> str:
    if not records:
        return (
            '<section class="transmission-deck"><div class="deck-head">'
            f'<span class="deck-title">{html.escape(title)}</span><span class="deck-count">0 PACKETS</span></div>'
            '<div class="deck-empty">NO TRANSMISSIONS YET // START THE EVAL TO WATCH EVERY EXACT PAYLOAD</div></section>'
        )
    counts = Counter(str(r.get("stage", "?")) for r in records)
    breakdown = " · ".join(f"{html.escape(k)} {v}" for k, v in counts.items())
    cards = []
    for idx, rec in enumerate(records, 1):
        stage = str(rec.get("stage", "UNKNOWN")).upper()
        stage_class = "stage-" + stage.lower().replace("_", "-").replace(" ", "-")
        model = html.escape(str(rec.get("model", "local classifier")))
        item = html.escape(str(rec.get("item", "")))
        attempt = rec.get("attempt")
        messages = []
        for message in rec.get("messages", []):
            role = html.escape(str(message.get("role", "input")))
            content = html.escape(str(message.get("content", "")))
            messages.append(f'<div class="msg"><span class="msg-role">{role}</span><pre>{content}</pre></div>')
        meta = f'<div class="tx-meta">Attempt {int(attempt)}</div>' if attempt is not None else ""
        opened = " open" if idx == len(records) else ""
        cards.append(
            f'<details class="tx"{opened}><summary><span class="tx-num">#{idx:03}</span>'
            f'<span class="tx-stage {stage_class}">{html.escape(stage)}</span>'
            f'<span class="tx-model">{model}</span><span class="tx-item">{item}</span></summary>'
            f'<div class="tx-body">{"".join(messages)}{meta}</div></details>'
        )
    return (
        '<section class="transmission-deck"><div class="deck-head">'
        f'<span class="deck-title">{html.escape(title)}</span><span class="deck-count">{len(records)} PACKETS</span></div>'
        f'<div class="deck-note">Exact, unabridged messages sent by this run. {breakdown}. Click a packet to inspect every role.</div>'
        f'{"".join(cards)}</section>'
    )
