// How far it goes: cross-scenario transfer, heterogeneous pairings, data efficiency, evaluator robustness.
function Reach() {
  const {
    SectionHead,
    StatCard,
    MiniTable,
    Section
  } = window.Viz;
  const offline = [{
    m: 'Sotopia-Ω (DSI)',
    g: '7.31',
    o: '3.51'
  }, {
    m: 'Think-on-Your-Feet (AMPO)',
    g: '7.85',
    o: '3.54'
  }, {
    m: 'ALSO (Ours)',
    g: '7.26',
    o: {
      v: '3.58',
      best: true
    }
  }];
  const evals = [{
    m: 'DeepSeek-V3.2',
    o: {
      v: '3.91',
      best: true
    }
  }, {
    m: 'GPT-4o-mini',
    o: '3.85'
  }, {
    m: 'GPT-4o',
    o: '3.78'
  }];
  return /*#__PURE__*/React.createElement(Section, {
    id: "reach",
    bg: "var(--surface-section-alt)",
    borderTop: true
  }, /*#__PURE__*/React.createElement(SectionHead, {
    eyebrow: "How far it goes",
    title: "It transfers, it pairs, and it barely costs anything.",
    subtitle: "Beyond the main benchmark, ALSO holds up under distribution shift, heterogeneous opponents, alternate judges, and a fraction of the data offline methods need."
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fit, minmax(232px, 1fr))',
      gap: 16,
      marginBottom: 24
    }
  }, /*#__PURE__*/React.createElement(StatCard, {
    value: "+13.5%",
    delta: "zero-shot",
    deltaTone: "positive",
    accent: "var(--also-agent-blue)",
    label: "Overall on unseen scenarios",
    sub: "3.60 vs 3.17 transferring to 7 held-out Sotopia-Hard scenarios \u2014 no test-time adaptation."
  }), /*#__PURE__*/React.createElement(StatCard, {
    value: "+3\u201328%",
    accent: "var(--also-persona-purple)",
    label: "Across every model dyad",
    sub: "Consistent gains over baseline on all 6 DeepSeek \xD7 Qwen \xD7 GPT-4o-mini pairings."
  }), /*#__PURE__*/React.createElement(StatCard, {
    value: "~100\xD7",
    accent: "var(--also-agent-orange-deep)",
    label: "Less data than offline methods",
    sub: "Beats offline strategy-injection while using no pre-collected episodes (vs ~2,000)."
  }), /*#__PURE__*/React.createElement(StatCard, {
    value: "\u03C1 = 0.86",
    accent: "var(--also-sage)",
    label: "Surrogate \u2194 realized reward",
    sub: "Spearman rank correlation between predicted and observed turn rewards."
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: '1.3fr 1fr',
      gap: 24,
      alignItems: 'start'
    },
    className: "two-col"
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: '22px 24px',
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: 'var(--also-ink)',
      marginBottom: 4
    }
  }, "vs. offline strategy-injection"), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 13,
      color: 'var(--text-muted)',
      marginBottom: 14
    }
  }, "Qwen-7B self-play \xB7 ALSO needs no offline training data"), /*#__PURE__*/React.createElement(MiniTable, {
    columns: [{
      key: 'm',
      label: 'Method'
    }, {
      key: 'g',
      label: 'Goal',
      align: 'right'
    }, {
      key: 'o',
      label: 'Overall',
      align: 'right'
    }],
    rows: offline
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: '22px 24px',
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: 'var(--also-ink)',
      marginBottom: 4
    }
  }, "Robust to the turn-level judge"), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 13,
      color: 'var(--text-muted)',
      marginBottom: 14
    }
  }, "Final judge fixed to GPT-4o \xB7 Overall"), /*#__PURE__*/React.createElement(MiniTable, {
    columns: [{
      key: 'm',
      label: 'Shaping evaluator'
    }, {
      key: 'o',
      label: 'Overall',
      align: 'right'
    }],
    rows: evals
  }))));
}
window.Reach = Reach;