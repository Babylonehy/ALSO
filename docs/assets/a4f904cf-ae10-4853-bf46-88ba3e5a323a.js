// Under the hood — appendix findings: pool size, diversity, dynamic discovery, surrogate architecture.
function DeepDives() {
  const {
    SectionHead,
    HBar,
    Section
  } = window.Viz;
  const Card = ({
    title,
    take,
    children
  }) => /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: 24,
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("h3", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 16,
      fontWeight: 700,
      color: 'var(--also-ink)',
      margin: '0 0 16px'
    }
  }, title), children, /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 13,
      color: 'var(--text-secondary)',
      lineHeight: 1.5,
      margin: '16px 0 0',
      paddingTop: 14,
      borderTop: '1px solid var(--border-hairline)'
    }
  }, take));
  return /*#__PURE__*/React.createElement(Section, {
    id: "deepdives",
    bg: "#fff"
  }, /*#__PURE__*/React.createElement(SectionHead, {
    eyebrow: "Under the hood",
    title: "What we learned tuning the bandit.",
    subtitle: "Appendix ablations on the structure of the strategy space and the surrogate. Twelve diverse arms is the sweet spot; the pool can even grow itself online."
  }), /*#__PURE__*/React.createElement("div", {
    className: "quad",
    style: {
      display: 'grid',
      gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
      gap: 14
    }
  }, /*#__PURE__*/React.createElement(Card, {
    title: "Strategy pool size",
    take: "Performance peaks at 12 arms. More arms overrun the exploration budget \u2014 the limit is interaction, not surrogate capacity."
  }, [['6 arms', 3.45], ['12 arms', 3.91], ['24 arms', 3.61], ['48 arms', 3.29]].map(([l, v], i) => /*#__PURE__*/React.createElement(HBar, {
    key: i,
    label: l,
    value: v,
    min: 3.2,
    max: 4.0,
    labelW: 70,
    highlight: l === '12 arms',
    color: l === '12 arms' ? 'var(--also-agent-blue)' : 'var(--also-gray-300)'
  }))), /*#__PURE__*/React.createElement(Card, {
    title: "Semantic diversity",
    take: "+29.9% Overall going from 2 \u2192 6 theory families at a fixed 12-arm budget. Diversity, not count, drives the gains."
  }, [['2 categories', 3.01], ['4 categories', 3.40], ['6 categories', 3.91]].map(([l, v], i) => /*#__PURE__*/React.createElement(HBar, {
    key: i,
    label: l,
    value: v,
    min: 2.9,
    max: 4.0,
    labelW: 94,
    highlight: l === '6 categories',
    color: l === '6 categories' ? 'var(--also-sage)' : 'var(--also-gray-300)'
  }))), /*#__PURE__*/React.createElement(Card, {
    title: "Surrogate architecture",
    take: "The surrogate runs on continuous embeddings, so a compact 1-layer MLP generalizes best \u2014 the 2-layer variant overfits."
  }, [['Linear', 3.65], ['1-layer MLP', 3.73], ['2-layer MLP', 3.53]].map(([l, v], i) => /*#__PURE__*/React.createElement(HBar, {
    key: i,
    label: l,
    value: v,
    min: 3.4,
    max: 3.8,
    labelW: 94,
    highlight: l === '1-layer MLP',
    color: l === '1-layer MLP' ? 'var(--also-persona-purple)' : 'var(--also-gray-300)'
  }))), /*#__PURE__*/React.createElement(Card, {
    title: "Self-expanding pool",
    take: "Because new strategies need only an embedding, ALSO can mine its own top performers and paraphrase them online \u2014 matching Overall while lifting Goal."
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 16
    }
  }, [['ALSO', '7.93', '3.91', 'var(--also-gray-300)'], ['ALSO + Dynamic', '8.39', '3.92', 'var(--also-agent-orange)']].map(([l, g, o, c], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      flex: 1,
      background: 'var(--surface-section-alt)',
      borderRadius: 12,
      padding: '14px 16px',
      borderTop: '3px solid ' + c
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 12.5,
      fontWeight: 700,
      color: 'var(--also-ink)',
      marginBottom: 8
    }
  }, l), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 13,
      color: 'var(--text-secondary)'
    }
  }, "Goal ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, g)), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 13,
      color: 'var(--text-secondary)',
      marginTop: 2
    }
  }, "Overall ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, o))))))));
}
window.DeepDives = DeepDives;