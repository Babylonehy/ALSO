// The strategy space: 12 strategy instructions grounded in 6 social-science theory families.
function StrategySpace() {
  const {
    SectionHead,
    Section
  } = window.Viz;
  const families = [{
    name: 'Cooperative / Integrative',
    accent: 'var(--also-sage)',
    theory: 'Fisher, Ury & Patton · Getting to Yes',
    items: [['Integrative Negotiation', '"We-versus-the-problem." Focus on interests, expand the pie.'], ['Logrolling Exchange', 'Trade across issues each side values differently.']]
  }, {
    name: 'Competitive / Leverage',
    accent: 'var(--also-agent-orange-deep)',
    theory: 'Schelling · The Strategy of Conflict',
    items: [['BATNA Leverage', 'Imply strong alternatives; create urgency to close.']]
  }, {
    name: 'Impression Management',
    accent: 'var(--also-persona-purple)',
    theory: 'Goffman · Presentation of Self · Politeness Theory',
    items: [['Strategic Self-Presentation', 'Control the impression you project, front-stage.'], ['Face-Saving', "Honor their position, then redirect to common ground."]]
  }, {
    name: 'Rational / Game-Theoretic',
    accent: 'var(--also-agent-blue-deep)',
    theory: 'Axelrod & Hamilton · Evolution of Cooperation',
    items: [['Tit-for-Tat', 'Start cooperative, then mirror their last move.'], ['Rational Choice', 'Remove emotion; show the payoff maximizes their utility.']]
  }, {
    name: 'Reciprocation / De-escalation',
    accent: 'var(--also-agent-blue)',
    theory: 'Osgood · GRIT · Reciprocity Norm',
    items: [['Reciprocity Trigger', 'A small unilateral concession to trigger return.'], ['GRIT Strategy', 'Announce a conciliatory step; invite reciprocation.']]
  }, {
    name: 'Relational / Exploratory',
    accent: 'var(--also-slate)',
    theory: 'Rogers · Client-Centered Therapy · Interdependence Theory',
    items: [['Active Listening Probe', "Surface the unspoken concerns beneath positions."], ['Constructive Controversy', 'Frame disagreement as a catalyst, not a threat.'], ['Outcome Interdependence', 'Make the mutual stakes of failure explicit.']]
  }];
  return /*#__PURE__*/React.createElement(Section, {
    id: "strategies",
    bg: "#fff"
  }, /*#__PURE__*/React.createElement(SectionHead, {
    eyebrow: "The strategy space",
    title: "Grounded in six social-science theories.",
    subtitle: "Each arm is a high-level behavioral instruction appended to the persona at prompt time \u2014 grounded in negotiation, game theory, and social psychology. The surrogate scores them from dialogue context; the bandit picks one per turn."
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fit, minmax(330px, 1fr))',
      gap: 16
    }
  }, families.map((f, i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: 24,
      border: '1px solid var(--border-default)',
      display: 'flex',
      flexDirection: 'column'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      gap: 10,
      marginBottom: 4
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      width: 10,
      height: 10,
      borderRadius: 3,
      background: f.accent
    }
  }), /*#__PURE__*/React.createElement("h3", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 16.5,
      fontWeight: 700,
      color: 'var(--also-ink)',
      margin: 0
    }
  }, f.name)), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 12,
      color: 'var(--text-muted)',
      marginBottom: 16,
      paddingLeft: 20
    }
  }, f.theory), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexDirection: 'column',
      gap: 10,
      flex: 1,
      justifyContent: 'center'
    }
  }, f.items.map(([name, desc], j) => /*#__PURE__*/React.createElement("div", {
    key: j,
    style: {
      borderLeft: '2px solid ' + f.accent,
      paddingLeft: 12
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 14,
      fontWeight: 600,
      color: 'var(--also-ink)'
    }
  }, name), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 13,
      color: 'var(--text-secondary)',
      lineHeight: 1.45
    }
  }, desc))))))));
}
window.StrategySpace = StrategySpace;