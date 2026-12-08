// What each piece buys: component ablation (Table 3) + bilateral vs unilateral (Fig 5).
function Ablations() {
  const {
    SectionHead,
    HBar,
    Section
  } = window.Viz;
  const comp = [['ALSO (full)', 3.91, true, null], ['– EXP3 selector', 3.61, false, 'ε-greedy instead'], ['– Score smoothing', 3.57, false, 'Rel drops to 2.25'], ['– Context embedding', 3.51, false, null], ['– Neural surrogate', 3.33, false, '−34.9% Relationship']];
  const bilat = [['DeepSeek-V3.2', [['P1-only', 3.842], ['P2-only', 3.755], ['Bilateral', 3.955]], 'p < 0.01']];
  return /*#__PURE__*/React.createElement(Section, {
    id: "ablations",
    bg: "#fff"
  }, /*#__PURE__*/React.createElement(SectionHead, {
    eyebrow: "What each piece buys",
    title: "Our design carries the system.",
    subtitle: "Removing one design element at a time on Sotopia-Hard. Every part of ALSO's design pulls its weight \u2014 together our components deliver the gains, and ablating any core piece costs accuracy."
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: '1.2fr 1fr',
      gap: 44,
      alignItems: 'start'
    },
    className: "two-col"
  }, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: 'var(--also-ink)',
      marginBottom: 14
    }
  }, "Component-wise ablation \xB7 Overall"), /*#__PURE__*/React.createElement("div", {
    style: {
      background: 'var(--surface-section-alt)',
      borderRadius: 16,
      padding: '20px 22px',
      border: '1px solid var(--border-default)'
    }
  }, comp.map(([l, v, hi, note], i) => /*#__PURE__*/React.createElement(HBar, {
    key: i,
    label: l,
    note: note,
    value: v,
    min: 3.2,
    max: 4.0,
    highlight: hi,
    labelW: 150,
    color: hi ? 'linear-gradient(90deg, var(--also-agent-blue), var(--also-persona-purple))' : 'var(--also-gray-300)'
  })))), /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: 'var(--also-ink)',
      marginBottom: 14
    }
  }, "Bilateral beats unilateral \xB7 Overall"), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexDirection: 'column',
      gap: 16
    }
  }, bilat.map(([model, rows, sig], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      background: '#fff',
      borderRadius: 14,
      padding: '18px 20px',
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'baseline',
      marginBottom: 8
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 14,
      fontWeight: 700,
      color: 'var(--also-ink)'
    }
  }, model), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 11.5,
      color: 'var(--reward-positive-fg)'
    }
  }, sig)), rows.map(([l, v], j) => /*#__PURE__*/React.createElement(HBar, {
    key: j,
    label: l,
    value: v,
    min: 3.7,
    max: 3.98,
    labelW: 88,
    highlight: l === 'Bilateral',
    color: l === 'Bilateral' ? 'var(--also-agent-blue)' : 'var(--also-gray-300)'
  }))))))));
}
window.Ablations = Ablations;