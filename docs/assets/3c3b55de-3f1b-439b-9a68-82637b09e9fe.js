// Evidence: every strategy beats no-strategy (Fig 10e) + scenario-specific convergence (Fig 10a-d).
function Evidence() {
  const {
    SectionHead,
    HBar
  } = window.Viz;
  const rank = [['Rational Choice', 4.00, 39, true], ['Constructive Controversy', 4.00, 65, true], ['Logrolling', 3.99, 56, true], ['Tit-for-Tat', 3.92, 81, false], ['Face-Saving', 3.92, 52, false], ['Outcome Interdependence', 3.91, 86, false], ['GRIT', 3.90, 58, false], ['BATNA Leverage', 3.88, 72, false], ['Integrative Negotiation', 3.87, 76, false], ['Self-Presentation', 3.86, 66, false], ['Active Listening', 3.84, 78, false], ['Reciprocity Trigger', 3.80, 72, false]];
  const conv = [['Relationship-sensitive negotiation', 'Face-Saving', '4.36', 'var(--also-persona-purple)'], ['Collaborative problem-solving', 'Integrative Negotiation', '4.00', 'var(--also-sage)'], ['Analytical discussion', 'Rational Choice', '4.50', 'var(--also-agent-blue)'], ['Trust-building interaction', 'Reciprocity Trigger', '3.71', 'var(--also-agent-orange)']];
  return /*#__PURE__*/React.createElement("section", {
    id: "evidence",
    style: {
      position: 'relative',
      overflow: 'hidden',
      background: '#101218'
    }
  }, /*#__PURE__*/React.createElement("div", {
    "aria-hidden": "true",
    style: {
      position: 'absolute',
      inset: 0,
      pointerEvents: 'none',
      background: 'radial-gradient(620px 320px at 15% 0%, rgba(217,107,26,0.16), transparent 60%)'
    }
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      position: 'relative',
      maxWidth: 1120,
      margin: '0 auto',
      padding: '90px 24px'
    }
  }, /*#__PURE__*/React.createElement(SectionHead, {
    dark: true,
    accent: "var(--also-agent-orange)",
    eyebrow: "Why it works",
    title: "Every social strategy beats no strategy.",
    subtitle: "Average final reward per strategy across all 450 scenarios (900 agent\u2013strategy pairs). The red line marks the No-Strategy baseline (3.79) \u2014 all twelve clear it, and Rational Choice and Constructive Controversy lead at 4.00."
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: '1.35fr 1fr',
      gap: 48,
      alignItems: 'start'
    },
    className: "two-col"
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      background: 'rgba(255,255,255,0.03)',
      border: '1px solid rgba(255,255,255,0.08)',
      borderRadius: 16,
      padding: '22px 24px'
    }
  }, rank.map(([l, v, n, hi], i) => /*#__PURE__*/React.createElement(HBar, {
    key: i,
    dark: true,
    label: l,
    note: 'n = ' + n,
    value: v,
    min: 3.75,
    max: 4.02,
    baseline: 3.79,
    color: hi ? 'linear-gradient(90deg, var(--also-agent-blue), var(--also-persona-purple))' : 'rgba(255,255,255,0.32)',
    highlight: hi,
    labelW: 186
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      gap: 8,
      marginTop: 14,
      fontFamily: 'var(--font-body)',
      fontSize: 12,
      color: 'rgba(255,255,255,0.5)'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      width: 2,
      height: 14,
      background: 'var(--also-red-fg)'
    }
  }), " No-Strategy baseline \xB7 3.79")), /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: '#fff',
      marginBottom: 6
    }
  }, "Different rooms, different plays"), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 14,
      color: 'rgba(255,255,255,0.6)',
      lineHeight: 1.55,
      margin: '0 0 18px'
    }
  }, "The bandit converges to a ", /*#__PURE__*/React.createElement("em", null, "scenario-specific"), " optimum \u2014 no single strategy wins everywhere."), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexDirection: 'column',
      gap: 10
    }
  }, conv.map(([scen, strat, r, c], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      background: 'rgba(255,255,255,0.04)',
      border: '1px solid rgba(255,255,255,0.08)',
      borderRadius: 12,
      padding: '14px 16px',
      borderLeft: '3px solid ' + c
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 12,
      color: 'rgba(255,255,255,0.5)'
    }
  }, scen), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'baseline',
      marginTop: 3
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15.5,
      fontWeight: 700,
      color: '#fff'
    }
  }, strat), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 13,
      fontWeight: 600,
      color: 'var(--also-sage)'
    }
  }, "R ", r)))))))));
}
window.Evidence = Evidence;