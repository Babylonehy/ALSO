// Highlights strip + Abstract + Framework (light sections).
function Highlights() {
  const items = [['+16.6%', 'Overall · Sotopia-Hard', 'vs. static-persona baseline'], ['+83.8%', 'Relationship gain', 'the largest source of improvement'], ['0', 'LLM weights fine-tuned', 'prompt-time strategy injection only']];
  return /*#__PURE__*/React.createElement("section", {
    style: {
      background: '#fff',
      paddingTop: 160
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: 1120,
      margin: '0 auto',
      padding: '0 24px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
      gap: 1,
      background: 'var(--border-default)',
      border: '1px solid var(--border-default)',
      borderRadius: 16,
      overflow: 'hidden'
    }
  }, items.map(([v, l, s], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      background: '#fff',
      padding: '26px 24px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 38,
      fontWeight: 800,
      letterSpacing: '-0.03em',
      lineHeight: 1,
      color: 'var(--also-ink)'
    }
  }, v), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 13.5,
      fontWeight: 600,
      color: 'var(--text-primary)',
      marginTop: 10
    }
  }, l), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 12.5,
      color: 'var(--text-muted)',
      marginTop: 3
    }
  }, s))))));
}
function Eyebrow({
  children,
  color
}) {
  return /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 700,
      letterSpacing: '0.06em',
      textTransform: 'uppercase',
      color: color || 'var(--also-blue-link)',
      marginBottom: 12
    }
  }, children);
}
function AbstractSection() {
  return /*#__PURE__*/React.createElement("section", {
    id: "abstract",
    style: {
      background: '#fff'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: 1120,
      margin: '0 auto',
      padding: '90px 24px 44px',
      display: 'grid',
      gridTemplateColumns: 'minmax(0, 0.9fr) minmax(0, 1.4fr)',
      gap: 56,
      alignItems: 'start'
    },
    className: "two-col"
  }, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement(Eyebrow, null, "The problem"), /*#__PURE__*/React.createElement("h2", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 'clamp(28px, 3.5vw, 40px)',
      fontWeight: 800,
      letterSpacing: '-0.025em',
      lineHeight: 1.1,
      color: 'var(--also-ink)',
      margin: 0
    }
  }, "Static personas get stuck. Real conversations don't.")), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 17,
      lineHeight: 1.7,
      color: 'var(--text-secondary)'
    }
  }, /*#__PURE__*/React.createElement("p", {
    style: {
      marginTop: 0
    }
  }, "Social simulation is a compelling testbed for social intelligence, where agents interact through multi-turn dialogues under evolving contexts and strategically adapting opponents. These environments are inherently ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, "non-stationary"), " \u2014 yet most LLM-based agents rely on static personas, and offline RL or external planners assume stationarity and incur heavy training overhead."), /*#__PURE__*/React.createElement("p", {
    style: {
      marginBottom: 0
    }
  }, "ALSO formulates multi-turn interaction as an ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, "adversarial bandit"), " problem and introduces a ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, "lightweight neural surrogate"), " that predicts rewards from interaction histories \u2014 enabling sample-efficient exploration and continuous online adaptation. On the ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, "Sotopia"), "benchmark it consistently beats static baselines and prior optimization methods."))), /*#__PURE__*/React.createElement("figure", {
    style: {
      maxWidth: 1120,
      margin: '0 auto',
      padding: '0 24px 90px'
    }
  }, /*#__PURE__*/React.createElement(HeroScene, null)));
}
function FrameworkSection() {
  const bullets = [['fa-dice', 'Adversarial bandit', 'No stochastic assumption on opponents — works against shifting, deceptive, or stronger partners.', 'var(--also-agent-blue)'], ['fa-syringe', 'Strategy injection', 'No weights updated. High-level behaviors (build rapport, apply scarcity) are swapped at prompt time.', 'var(--also-agent-orange-deep)'], ['fa-brain', 'Neural reward surrogate', 'A small network predicts per-arm rewards from history, sharply cutting exploration cost.', 'var(--also-persona-purple)'], ['fa-infinity', 'Online & episode-free', 'Adaptation happens within a single interaction — no offline retraining, no episode resets.', 'var(--also-slate)']];
  return /*#__PURE__*/React.createElement("section", {
    id: "framework",
    style: {
      background: 'var(--surface-section-alt)',
      borderTop: '1px solid var(--border-hairline)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: 1120,
      margin: '0 auto',
      padding: '90px 24px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: 'center',
      maxWidth: 720,
      margin: '0 auto 44px'
    }
  }, /*#__PURE__*/React.createElement(Eyebrow, null, "How it works"), /*#__PURE__*/React.createElement("h2", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 'clamp(28px, 3.5vw, 40px)',
      fontWeight: 800,
      letterSpacing: '-0.025em',
      lineHeight: 1.1,
      color: 'var(--also-ink)',
      margin: 0
    }
  }, "A bandit picks the strategy. A surrogate scores the room.")), /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: 18,
      border: '1px solid var(--border-default)',
      boxShadow: 'var(--shadow-card)'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: "../../assets/framework.png",
    alt: "ALSO architecture overview",
    style: {
      width: '100%',
      display: 'block',
      borderRadius: 8
    }
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))',
      gap: 16,
      marginTop: 24
    }
  }, bullets.map(([icon, h, b, c], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      background: '#fff',
      borderRadius: 14,
      padding: 22,
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      width: 38,
      height: 38,
      borderRadius: 10,
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      background: c,
      color: '#fff',
      fontSize: 16
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: 'fas ' + icon
  })), /*#__PURE__*/React.createElement("h3", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 16,
      fontWeight: 700,
      color: 'var(--also-ink)',
      margin: '16px 0 6px'
    }
  }, h), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 14,
      lineHeight: 1.55,
      color: 'var(--text-secondary)',
      margin: 0
    }
  }, b))))));
}
window.Highlights = Highlights;
window.AbstractSection = AbstractSection;
window.FrameworkSection = FrameworkSection;