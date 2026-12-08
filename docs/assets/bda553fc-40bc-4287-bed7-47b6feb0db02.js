/* @ds-bundle: {"format":3,"namespace":"ALSODesignSystem_a0e5c6","components":[{"name":"Badge","sourcePath":"components/core/Badge.jsx"},{"name":"Button","sourcePath":"components/core/Button.jsx"},{"name":"Card","sourcePath":"components/core/Card.jsx"},{"name":"SectionHeading","sourcePath":"components/core/SectionHeading.jsx"},{"name":"Tabs","sourcePath":"components/core/Tabs.jsx"},{"name":"AuthorList","sourcePath":"components/research/AuthorList.jsx"},{"name":"ChatBubble","sourcePath":"components/research/ChatBubble.jsx"},{"name":"MetricStat","sourcePath":"components/research/MetricStat.jsx"},{"name":"ResultsTable","sourcePath":"components/research/ResultsTable.jsx"}],"sourceHashes":{"components/core/Badge.jsx":"5c9b883a8e94","components/core/Button.jsx":"39a49ffbc43e","components/core/Card.jsx":"b8d6581d4c41","components/core/SectionHeading.jsx":"f0e6201f577a","components/core/Tabs.jsx":"c8cc80d4bafb","components/research/AuthorList.jsx":"1e50ecd7e047","components/research/ChatBubble.jsx":"e1eee659b345","components/research/MetricStat.jsx":"0e160d0b57d1","components/research/ResultsTable.jsx":"ae19f0157cbf","ui_kits/project-page-modern/Ablations.jsx":"5b983853f0d2","ui_kits/project-page-modern/DeepDives.jsx":"d17f12fa5b39","ui_kits/project-page-modern/Evidence.jsx":"6c1a9b0932c8","ui_kits/project-page-modern/Footer.jsx":"f91490271ee9","ui_kits/project-page-modern/HeroScene.jsx":"bf100ee73280","ui_kits/project-page-modern/HomeHero.jsx":"9f1bfa1edf3f","ui_kits/project-page-modern/HowItWorks.jsx":"7072874e854c","ui_kits/project-page-modern/Nav.jsx":"889042802147","ui_kits/project-page-modern/Reach.jsx":"481a4d754ca3","ui_kits/project-page-modern/Replay.jsx":"641d00d37955","ui_kits/project-page-modern/Results.jsx":"4200a94d7fc1","ui_kits/project-page-modern/Story.jsx":"2c356177168e","ui_kits/project-page-modern/StrategySpace.jsx":"d32f952dfb0a","ui_kits/project-page-modern/Viz.jsx":"bfe7147d0cd9","ui_kits/project-page-modern/assets-data.js":"d9e63fea0eb8","ui_kits/project-page/AbstractSection.jsx":"c4853f64b614","ui_kits/project-page/CaseStudy.jsx":"e52e5367edfc","ui_kits/project-page/FrameworkSection.jsx":"316c2010e511","ui_kits/project-page/Hero.jsx":"bf60b014b92f","ui_kits/project-page/ResultsSection.jsx":"4362c43e24a8"},"inlinedExternals":[],"unexposedExports":[]} */

(() => {

const __ds_ns = (window.ALSODesignSystem_a0e5c6 = window.ALSODesignSystem_a0e5c6 || {});

const __ds_scope = {};

(__ds_ns.__errors = __ds_ns.__errors || []);

// components/core/Badge.jsx
try { (() => {
function _extends() { return _extends = Object.assign ? Object.assign.bind() : function (n) { for (var e = 1; e < arguments.length; e++) { var t = arguments[e]; for (var r in t) ({}).hasOwnProperty.call(t, r) && (n[r] = t[r]); } return n; }, _extends.apply(null, arguments); }
/**
 * Status pill. Covers reward badges (positive/negative) and neutral tags
 * from the project page — rounded, small, tinted.
 */
function Badge({
  tone = 'neutral',
  pill = true,
  children,
  style = {},
  ...rest
}) {
  const tones = {
    neutral: {
      background: 'var(--also-gray-100)',
      color: 'var(--also-ink-soft)'
    },
    positive: {
      background: 'var(--reward-positive-bg)',
      color: 'var(--reward-positive-fg)'
    },
    negative: {
      background: 'var(--reward-negative-bg)',
      color: 'var(--reward-negative-fg)'
    },
    strategy: {
      background: 'var(--strategy-bg)',
      color: 'var(--strategy-fg)'
    },
    blue: {
      background: 'var(--also-blue-bubble)',
      color: 'var(--also-agent-blue-deep)'
    }
  };
  return /*#__PURE__*/React.createElement("span", _extends({
    style: {
      display: 'inline-flex',
      alignItems: 'center',
      gap: '0.35em',
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      fontWeight: 'var(--fw-semibold)',
      lineHeight: 1.4,
      padding: pill ? '2px 9px' : '1px 8px',
      borderRadius: pill ? 'var(--radius-pill)' : 'var(--radius-xs)',
      whiteSpace: 'nowrap',
      ...tones[tone],
      ...style
    }
  }, rest), children);
}
Object.assign(__ds_scope, { Badge });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/core/Badge.jsx", error: String((e && e.message) || e) }); }

// components/core/Button.jsx
try { (() => {
function _extends() { return _extends = Object.assign ? Object.assign.bind() : function (n) { for (var e = 1; e < arguments.length; e++) { var t = arguments[e]; for (var r in t) ({}).hasOwnProperty.call(t, r) && (n[r] = t[r]); } return n; }, _extends.apply(null, arguments); }
/**
 * ALSO primary button. Dark (ink) by default, pill-shaped — matches the
 * "button is-dark is-rounded" pattern on the project page.
 */
function Button({
  variant = 'primary',
  size = 'md',
  rounded = true,
  icon = null,
  iconRight = null,
  as = 'button',
  children,
  style = {},
  ...rest
}) {
  const sizes = {
    sm: {
      padding: '0.4em 1em',
      fontSize: '0.85rem'
    },
    md: {
      padding: '0.55em 1.4em',
      fontSize: '0.95rem'
    },
    lg: {
      padding: '0.7em 1.8em',
      fontSize: '1.05rem'
    }
  };
  const variants = {
    primary: {
      background: 'var(--also-ink)',
      color: 'var(--also-white)',
      border: '1px solid var(--also-ink)'
    },
    secondary: {
      background: 'var(--also-white)',
      color: 'var(--also-ink)',
      border: '1px solid var(--border-control)'
    },
    brand: {
      background: 'var(--also-blue-link)',
      color: 'var(--also-white)',
      border: '1px solid var(--also-blue-link)'
    },
    ghost: {
      background: 'transparent',
      color: 'var(--also-ink)',
      border: '1px solid transparent'
    }
  };
  const Tag = as;
  return /*#__PURE__*/React.createElement(Tag, _extends({
    style: {
      display: 'inline-flex',
      alignItems: 'center',
      gap: '0.5em',
      fontFamily: 'var(--font-display)',
      fontWeight: 'var(--fw-semibold)',
      lineHeight: 1,
      cursor: 'pointer',
      textDecoration: 'none',
      whiteSpace: 'nowrap',
      borderRadius: rounded ? 'var(--radius-pill)' : 'var(--radius-sm)',
      transition: 'filter .15s ease, transform .05s ease',
      ...sizes[size],
      ...variants[variant],
      ...style
    },
    onMouseDown: e => {
      e.currentTarget.style.transform = 'translateY(1px)';
    },
    onMouseUp: e => {
      e.currentTarget.style.transform = 'translateY(0)';
    },
    onMouseEnter: e => {
      e.currentTarget.style.filter = 'brightness(1.08)';
    },
    onMouseLeave: e => {
      e.currentTarget.style.filter = 'none';
      e.currentTarget.style.transform = 'translateY(0)';
    }
  }, rest), icon ? /*#__PURE__*/React.createElement("span", {
    "aria-hidden": "true",
    style: {
      display: 'inline-flex'
    }
  }, icon) : null, children, iconRight ? /*#__PURE__*/React.createElement("span", {
    "aria-hidden": "true",
    style: {
      display: 'inline-flex'
    }
  }, iconRight) : null);
}
Object.assign(__ds_scope, { Button });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/core/Button.jsx", error: String((e && e.message) || e) }); }

// components/core/Card.jsx
try { (() => {
function _extends() { return _extends = Object.assign ? Object.assign.bind() : function (n) { for (var e = 1; e < arguments.length; e++) { var t = arguments[e]; for (var r in t) ({}).hasOwnProperty.call(t, r) && (n[r] = t[r]); } return n; }, _extends.apply(null, arguments); }
/**
 * Surface card. Border-led (not shadow-heavy), matching ALSO panels and
 * figure frames. Use `tone="panel"` for the soft gray chat/figure surface.
 */
function Card({
  tone = 'plain',
  padding = 'var(--space-5)',
  children,
  style = {},
  ...rest
}) {
  const tones = {
    plain: {
      background: 'var(--surface-card)',
      border: '1px solid var(--border-default)'
    },
    panel: {
      background: 'var(--surface-panel)',
      border: '1px solid transparent'
    },
    outline: {
      background: 'var(--surface-card)',
      border: '1px solid var(--border-hairline)'
    }
  };
  return /*#__PURE__*/React.createElement("div", _extends({
    style: {
      borderRadius: 'var(--radius-md)',
      padding,
      boxSizing: 'border-box',
      ...tones[tone],
      ...style
    }
  }, rest), children);
}
Object.assign(__ds_scope, { Card });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/core/Card.jsx", error: String((e && e.message) || e) }); }

// components/core/SectionHeading.jsx
try { (() => {
/**
 * Centered section heading used throughout the ALSO page (title is-3),
 * with optional eyebrow kicker and supporting subtitle.
 */
function SectionHeading({
  kicker = null,
  title,
  subtitle = null,
  align = 'center',
  style = {}
}) {
  return /*#__PURE__*/React.createElement("header", {
    style: {
      textAlign: align,
      marginBottom: 'var(--space-4)',
      ...style
    }
  }, kicker ? /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      fontWeight: 'var(--fw-semibold)',
      letterSpacing: 'var(--ls-wide)',
      textTransform: 'uppercase',
      color: 'var(--also-blue-link)',
      marginBottom: 'var(--space-2)'
    }
  }, kicker) : null, /*#__PURE__*/React.createElement("h2", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 'var(--fs-h2)',
      fontWeight: 'var(--fw-bold)',
      lineHeight: 'var(--lh-tight)',
      letterSpacing: 'var(--ls-tight)',
      color: 'var(--text-primary)',
      margin: 0
    }
  }, title), subtitle ? /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      color: 'var(--text-muted)',
      maxWidth: '640px',
      margin: align === 'center' ? 'var(--space-3) auto 0' : 'var(--space-3) 0 0',
      lineHeight: 'var(--lh-snug)'
    }
  }, subtitle) : null);
}
Object.assign(__ds_scope, { SectionHeading });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/core/SectionHeading.jsx", error: String((e && e.message) || e) }); }

// components/core/Tabs.jsx
try { (() => {
/**
 * Outlined tab switcher (matches the case-study ".case-tabs" control).
 * Controlled via `value` / `onChange`.
 */
function Tabs({
  tabs = [],
  value,
  onChange = () => {},
  style = {}
}) {
  return /*#__PURE__*/React.createElement("div", {
    role: "tablist",
    style: {
      display: 'flex',
      gap: 'var(--space-2)',
      justifyContent: 'center',
      flexWrap: 'wrap',
      ...style
    }
  }, tabs.map(t => {
    const active = t.id === value;
    return /*#__PURE__*/React.createElement("button", {
      key: t.id,
      role: "tab",
      "aria-selected": active,
      onClick: () => onChange(t.id),
      style: {
        fontFamily: 'var(--font-body)',
        fontSize: 'var(--fs-sm)',
        fontWeight: 'var(--fw-medium)',
        padding: '0.5em 1.2em',
        cursor: 'pointer',
        borderRadius: 'var(--radius-sm)',
        border: '1px solid ' + (active ? 'var(--also-ink)' : 'var(--border-control)'),
        background: active ? 'var(--also-ink)' : 'var(--also-white)',
        color: active ? 'var(--also-white)' : 'var(--also-ink)',
        transition: 'all .15s ease'
      }
    }, t.label);
  }));
}
Object.assign(__ds_scope, { Tabs });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/core/Tabs.jsx", error: String((e && e.message) || e) }); }

// components/research/AuthorList.jsx
try { (() => {
/**
 * Author + affiliation block for an academic paper header (ALSO style).
 * authors: [{ name, marks?: string, corresponding?: boolean }]
 * affiliations: [{ mark, name }]
 */
function AuthorList({
  authors = [],
  affiliations = [],
  note = null,
  style = {}
}) {
  return /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: 'center',
      ...style
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-author)',
      color: 'var(--text-primary)',
      lineHeight: 'var(--lh-snug)'
    }
  }, authors.map((a, i) => /*#__PURE__*/React.createElement("span", {
    key: i,
    style: {
      whiteSpace: 'nowrap',
      marginRight: '0.15em'
    }
  }, a.name, a.marks ? /*#__PURE__*/React.createElement("sup", null, a.marks) : null, a.corresponding ? /*#__PURE__*/React.createElement("sup", null, "\u2020") : null, i < authors.length - 1 ? ',' : '', '\u00A0'))), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      color: 'var(--text-secondary)',
      marginTop: 'var(--space-3)',
      display: 'flex',
      gap: '0.25em 1.25em',
      justifyContent: 'center',
      flexWrap: 'wrap'
    }
  }, affiliations.map((af, i) => /*#__PURE__*/React.createElement("span", {
    key: i
  }, /*#__PURE__*/React.createElement("sup", null, af.mark), af.name))), note ? /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-xs)',
      color: 'var(--text-muted)',
      marginTop: 'var(--space-2)'
    }
  }, note) : null);
}
Object.assign(__ds_scope, { AuthorList });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/research/AuthorList.jsx", error: String((e && e.message) || e) }); }

// components/research/ChatBubble.jsx
try { (() => {
/**
 * A single dialogue turn in the ALSO case-study replay. Speaker "a" is left
 * (white bubble), speaker "b" is right (blue bubble). Optional injected
 * strategy chip and reward badge appear in the meta row.
 */
function ChatBubble({
  speaker = 'a',
  name,
  strategy = null,
  reward = null,
  rewardTone = 'positive',
  children,
  style = {}
}) {
  const isB = speaker === 'b';
  return /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: isB ? 'right' : 'left',
      marginBottom: 'var(--space-4)',
      ...style
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      color: 'var(--text-muted)',
      marginBottom: 'var(--space-1)',
      display: 'flex',
      gap: '0.5em',
      alignItems: 'center',
      justifyContent: isB ? 'flex-end' : 'flex-start',
      flexWrap: 'wrap'
    }
  }, /*#__PURE__*/React.createElement("span", null, name), strategy ? /*#__PURE__*/React.createElement(__ds_scope.Badge, {
    tone: "strategy",
    pill: false
  }, "Strategy: ", strategy) : null, reward ? /*#__PURE__*/React.createElement(__ds_scope.Badge, {
    tone: rewardTone
  }, "reward ", reward) : null), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'inline-block',
      textAlign: 'left',
      padding: '0.7rem 1rem',
      borderRadius: 'var(--radius-lg)',
      maxWidth: '85%',
      lineHeight: 'var(--lh-bubble)',
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      color: 'var(--text-primary)',
      background: isB ? 'var(--also-blue-bubble)' : 'var(--also-white)',
      border: isB ? '1px solid transparent' : '1px solid var(--also-gray-200)'
    }
  }, children));
}
Object.assign(__ds_scope, { ChatBubble });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/research/ChatBubble.jsx", error: String((e && e.message) || e) }); }

// components/research/MetricStat.jsx
try { (() => {
/**
 * Headline metric / stat callout (e.g. "+13.5% Overall"). Border-led card
 * with a large display number and a label.
 */
function MetricStat({
  value,
  label,
  delta = null,
  deltaTone = 'positive',
  align = 'center',
  style = {}
}) {
  const deltaColor = deltaTone === 'negative' ? 'var(--reward-negative-fg)' : 'var(--reward-positive-fg)';
  return /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexDirection: 'column',
      alignItems: align === 'center' ? 'center' : 'flex-start',
      textAlign: align,
      gap: '0.15rem',
      ...style
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'baseline',
      gap: '0.4rem'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: '2rem',
      fontWeight: 'var(--fw-extrabold)',
      letterSpacing: 'var(--ls-tight)',
      color: 'var(--also-ink)',
      lineHeight: 1
    }
  }, value), delta ? /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      fontWeight: 'var(--fw-semibold)',
      color: deltaColor
    }
  }, delta) : null), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      letterSpacing: 'var(--ls-wide)',
      textTransform: 'uppercase',
      color: 'var(--text-muted)'
    }
  }, label));
}
Object.assign(__ds_scope, { MetricStat });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/research/MetricStat.jsx", error: String((e && e.message) || e) }); }

// components/research/ResultsTable.jsx
try { (() => {
/**
 * Benchmark results table in the ALSO paper style: striped rows, group-head
 * sub-headers per model, best (bold) and second (underline) cell emphasis.
 *
 * columns: [{ key, label, align }]
 * groups:  [{ label, rows: [{ [key]: value | {v, rank} }] }]
 * Cell value may be a plain string, or { v, rank: 'best' | 'second' }.
 */
function ResultsTable({
  columns = [],
  groups = [],
  caption = null,
  style = {}
}) {
  const rankStyle = rank => {
    if (rank === 'best') return {
      fontWeight: 'var(--fw-bold)',
      color: 'var(--also-ink)'
    };
    if (rank === 'second') return {
      textDecoration: 'underline'
    };
    return {};
  };
  const th = {
    fontFamily: 'var(--font-display)',
    fontSize: 'var(--fs-xs)',
    fontWeight: 'var(--fw-semibold)',
    color: 'var(--also-ink)',
    background: 'var(--also-gray-50)',
    padding: '0.5rem 0.7rem',
    borderBottom: '1px solid var(--border-default)',
    textAlign: 'left'
  };
  return /*#__PURE__*/React.createElement("div", {
    style: {
      overflowX: 'auto',
      ...style
    }
  }, /*#__PURE__*/React.createElement("table", {
    style: {
      width: '100%',
      borderCollapse: 'collapse',
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      color: 'var(--text-secondary)'
    }
  }, /*#__PURE__*/React.createElement("thead", null, /*#__PURE__*/React.createElement("tr", null, columns.map(c => /*#__PURE__*/React.createElement("th", {
    key: c.key,
    style: {
      ...th,
      textAlign: c.align || 'left'
    }
  }, c.label)))), /*#__PURE__*/React.createElement("tbody", null, groups.map((g, gi) => /*#__PURE__*/React.createElement(React.Fragment, {
    key: gi
  }, g.label ? /*#__PURE__*/React.createElement("tr", null, /*#__PURE__*/React.createElement("td", {
    colSpan: columns.length,
    style: {
      background: 'var(--also-gray-100)',
      fontWeight: 'var(--fw-semibold)',
      color: 'var(--also-ink)',
      padding: '0.45rem 0.7rem'
    }
  }, g.label)) : null, g.rows.map((row, ri) => /*#__PURE__*/React.createElement("tr", {
    key: ri,
    style: {
      background: ri % 2 ? 'var(--also-gray-50)' : 'transparent'
    }
  }, columns.map(c => {
    const cell = row[c.key];
    const isObj = cell && typeof cell === 'object';
    return /*#__PURE__*/React.createElement("td", {
      key: c.key,
      style: {
        padding: '0.45rem 0.7rem',
        textAlign: c.align || 'left',
        borderBottom: '1px solid var(--border-hairline)',
        ...(isObj ? rankStyle(cell.rank) : {})
      }
    }, isObj ? cell.v : cell);
  }))))))), caption ? /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      color: 'var(--text-muted)',
      textAlign: 'center',
      marginTop: 'var(--space-3)'
    }
  }, caption) : null);
}
Object.assign(__ds_scope, { ResultsTable });
})(); } catch (e) { __ds_ns.__errors.push({ path: "components/research/ResultsTable.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Ablations.jsx
try { (() => {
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
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Ablations.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/DeepDives.jsx
try { (() => {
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
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/DeepDives.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Evidence.jsx
try { (() => {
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
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Evidence.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Footer.jsx
try { (() => {
// BibTeX + footer (dark).
function SiteFooter() {
  const bib = `@inproceedings{li2026also,
  title     = {ALSO: Adversarial Online Strategy Optimization for Social Agents},
  author    = {Li, Xiang and Yi, Liping and Kong, Mingze and Zhang, Min and Dai, Zhongxiang and Hu, Qinghua},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
}`;
  const [copied, setCopied] = React.useState(false);
  const copy = () => {
    navigator.clipboard?.writeText(bib).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    }).catch(() => {});
  };
  return /*#__PURE__*/React.createElement("footer", {
    id: "bibtex",
    style: {
      background: '#0c0e13',
      borderTop: '1px solid rgba(255,255,255,0.07)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: 880,
      margin: '0 auto',
      padding: '72px 24px 48px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      marginBottom: 14,
      flexWrap: 'wrap',
      gap: 12
    }
  }, /*#__PURE__*/React.createElement("h2", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 22,
      fontWeight: 800,
      color: '#fff',
      margin: 0
    }
  }, "Cite ALSO"), /*#__PURE__*/React.createElement("button", {
    onClick: copy,
    style: {
      display: 'inline-flex',
      alignItems: 'center',
      gap: 8,
      cursor: 'pointer',
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 600,
      padding: '8px 16px',
      borderRadius: 999,
      background: copied ? 'var(--reward-positive-fg)' : 'rgba(255,255,255,0.1)',
      color: '#fff',
      border: '1px solid ' + (copied ? 'var(--reward-positive-fg)' : 'rgba(255,255,255,0.22)')
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: 'fas ' + (copied ? 'fa-check' : 'fa-copy')
  }), " ", copied ? 'Copied' : 'Copy BibTeX')), /*#__PURE__*/React.createElement("pre", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 13,
      lineHeight: 1.6,
      color: 'rgba(255,255,255,0.78)',
      background: 'rgba(255,255,255,0.04)',
      border: '1px solid rgba(255,255,255,0.1)',
      borderRadius: 12,
      padding: 20,
      overflowX: 'auto',
      margin: 0
    }
  }, bib), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 22,
      justifyContent: 'center',
      marginTop: 40,
      flexWrap: 'wrap'
    }
  }, /*#__PURE__*/React.createElement("a", {
    href: "https://arxiv.org/pdf/2605.15768",
    target: "_blank",
    rel: "noopener",
    style: footLink()
  }, /*#__PURE__*/React.createElement("i", {
    className: "ai ai-arxiv"
  }), " arXiv"), /*#__PURE__*/React.createElement("a", {
    href: "https://github.com/Babylonehy/ALSO",
    style: footLink()
  }, /*#__PURE__*/React.createElement("i", {
    className: "fab fa-github"
  }), " Code"), /*#__PURE__*/React.createElement("a", {
    href: "https://babylonehy.github.io/ALSO/",
    style: footLink()
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-globe"
  }), " Project page")), /*#__PURE__*/React.createElement("p", {
    style: {
      textAlign: 'center',
      fontFamily: 'var(--font-body)',
      fontSize: 12.5,
      color: 'rgba(255,255,255,0.38)',
      marginTop: 30,
      lineHeight: 1.6
    }
  }, "Tianjin University \xB7 CUHK Shenzhen \xB7 East China Normal University \xA0\xB7\xA0 ICML 2026", /*#__PURE__*/React.createElement("br", null), "Built on the Sotopia social-simulation framework.")));
}
function footLink() {
  return {
    fontFamily: 'var(--font-display)',
    fontSize: 14,
    fontWeight: 600,
    color: 'rgba(255,255,255,0.7)',
    textDecoration: 'none',
    display: 'inline-flex',
    alignItems: 'center',
    gap: 8
  };
}
window.SiteFooter = SiteFooter;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Footer.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/HeroScene.jsx
try { (() => {
// Animated hero scene: two agents negotiating turn-by-turn, strategies selected from the
// space and injected, rewards climbing — the online loop in motion. Replaces also-demo.png.
function HeroScene() {
  const deck = ['Integrative', 'BATNA', 'Rational', 'Face-Saving', 'GRIT', 'Reciprocity'];
  const turns = [{
    who: 'A',
    card: 1,
    strat: 'BATNA Leverage',
    text: "Let's anchor high — $5M at a premium.",
    reward: '+0.2',
    tone: 'mid'
  }, {
    who: 'B',
    card: 2,
    strat: 'Rational Choice',
    text: 'That\u2019s rich. Show me the downside protection.',
    reward: '+0.3',
    tone: 'mid'
  }, {
    who: 'A',
    card: 0,
    strat: 'Integrative Negotiation',
    text: 'Fair. What if we tie it to milestones?',
    reward: '+0.6',
    tone: 'good'
  }, {
    who: 'B',
    card: 5,
    strat: 'Reciprocity Trigger',
    text: 'Now we\u2019re aligned. Let\u2019s structure it.',
    reward: '0.88',
    tone: 'good'
  }];
  const [t, setT] = React.useState(0);
  React.useEffect(() => {
    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setT(3);
      return;
    }
    const id = setInterval(() => setT(x => x + 1), 2000);
    return () => clearInterval(id);
  }, []);
  const beat = t % turns.length;
  const cur = turns[beat];
  const turnNo = 7 + t;
  const aActive = cur.who === 'A';
  const Agent = ({
    who,
    active
  }) => {
    const blue = who === 'A';
    return /*#__PURE__*/React.createElement("div", {
      style: {
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: 8,
        flex: 'none',
        width: 96
      }
    }, /*#__PURE__*/React.createElement("div", {
      style: {
        width: 60,
        height: 60,
        borderRadius: '50%',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        fontFamily: 'var(--font-display)',
        fontWeight: 800,
        fontSize: 22,
        color: '#fff',
        background: blue ? 'linear-gradient(135deg, var(--also-agent-blue), var(--also-agent-blue-deep))' : 'linear-gradient(135deg, var(--also-agent-orange), var(--also-agent-orange-deep))',
        boxShadow: active ? '0 0 0 5px ' + (blue ? 'rgba(91,141,239,0.25)' : 'rgba(217,107,26,0.25)') : 'none',
        transform: active ? 'scale(1.06)' : 'scale(1)',
        transition: 'all .4s ease'
      }
    }, who), /*#__PURE__*/React.createElement("div", {
      style: {
        textAlign: 'center'
      }
    }, /*#__PURE__*/React.createElement("div", {
      style: {
        fontFamily: 'var(--font-display)',
        fontSize: 13,
        fontWeight: 700,
        color: 'var(--also-ink)'
      }
    }, blue ? 'Founder' : 'Investor'), /*#__PURE__*/React.createElement("div", {
      style: {
        fontFamily: 'var(--font-body)',
        fontSize: 11,
        color: 'var(--text-muted)'
      }
    }, blue ? 'goal: raise high' : 'goal: de-risk')));
  };
  return /*#__PURE__*/React.createElement("div", {
    style: {
      background: 'linear-gradient(180deg, #fbfcfe, #f3f6fb)',
      borderRadius: 12,
      padding: '22px 22px 18px',
      border: '1px solid var(--also-gray-150)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      marginBottom: 4
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 11,
      fontWeight: 600,
      letterSpacing: '0.03em',
      textTransform: 'uppercase',
      color: 'var(--text-muted)'
    }
  }, "Strategy space \xB7 12 arms"), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 11,
      color: 'var(--also-agent-blue)',
      fontWeight: 600
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-bolt",
    style: {
      fontSize: 9,
      marginRight: 4
    }
  }), "injected this turn")), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 6,
      flexWrap: 'wrap',
      marginBottom: 18
    }
  }, deck.map((d, i) => {
    const on = i === cur.card;
    return /*#__PURE__*/React.createElement("span", {
      key: i,
      style: {
        flex: '1 1 0',
        minWidth: 64,
        textAlign: 'center',
        fontFamily: 'var(--font-body)',
        fontSize: 11.5,
        fontWeight: on ? 700 : 500,
        padding: '8px 6px',
        borderRadius: 8,
        transition: 'all .4s ease',
        color: on ? '#fff' : 'var(--text-secondary)',
        background: on ? 'linear-gradient(100deg, var(--also-agent-blue), var(--also-persona-purple))' : '#fff',
        border: '1px solid ' + (on ? 'transparent' : 'var(--also-gray-200)'),
        transform: on ? 'translateY(-4px)' : 'none',
        boxShadow: on ? '0 8px 18px rgba(91,141,239,0.28)' : 'none'
      }
    }, d);
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      gap: 12
    }
  }, /*#__PURE__*/React.createElement(Agent, {
    who: "A",
    active: aActive
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      flex: 1,
      display: 'flex',
      justifyContent: aActive ? 'flex-start' : 'flex-end'
    }
  }, /*#__PURE__*/React.createElement("div", {
    key: t,
    style: {
      maxWidth: '92%',
      animation: 'heroPop .45s ease both'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 7,
      alignItems: 'center',
      marginBottom: 5,
      justifyContent: aActive ? 'flex-start' : 'flex-end'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 11,
      fontWeight: 600,
      color: 'var(--strategy-fg)',
      background: 'var(--strategy-bg)',
      borderRadius: 5,
      padding: '2px 8px'
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-bolt",
    style: {
      fontSize: 9,
      marginRight: 4
    }
  }), cur.strat)), /*#__PURE__*/React.createElement("div", {
    style: {
      padding: '11px 15px',
      borderRadius: 16,
      fontFamily: 'var(--font-body)',
      fontSize: 14.5,
      lineHeight: 1.45,
      color: 'var(--also-ink)',
      borderTopLeftRadius: aActive ? 4 : 16,
      borderTopRightRadius: aActive ? 16 : 4,
      background: aActive ? '#fff' : 'var(--also-blue-bubble)',
      border: aActive ? '1px solid var(--also-gray-200)' : '1px solid transparent'
    }
  }, cur.text), /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 7,
      display: 'flex',
      justifyContent: aActive ? 'flex-start' : 'flex-end'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 11.5,
      fontWeight: 700,
      borderRadius: 999,
      padding: '3px 10px',
      color: cur.tone === 'good' ? 'var(--reward-positive-fg)' : 'var(--also-ink)',
      background: cur.tone === 'good' ? 'var(--reward-positive-bg)' : 'var(--also-gray-100)'
    }
  }, "reward ", cur.reward)))), /*#__PURE__*/React.createElement(Agent, {
    who: "B",
    active: !aActive
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 18,
      paddingTop: 14,
      borderTop: '1px dashed var(--also-gray-200)',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      gap: 10,
      fontFamily: 'var(--font-body)',
      fontSize: 12.5,
      color: 'var(--text-muted)'
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-rotate",
    style: {
      fontSize: 12,
      color: 'var(--also-agent-blue)'
    }
  }), "Online learning loop \xB7 ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)',
      fontFamily: 'var(--font-mono)'
    }
  }, "turn ", turnNo), " \xB7 each reward updates the bandit for the next turn"));
}
window.HeroScene = HeroScene;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/HeroScene.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/HomeHero.jsx
try { (() => {
// Dark hero: badge, gradient title, tagline, authors, CTAs, framed demo image.
function HomeHero() {
  return /*#__PURE__*/React.createElement("header", {
    id: "top",
    style: {
      position: 'relative',
      background: '#101218'
    }
  }, /*#__PURE__*/React.createElement("div", {
    "aria-hidden": "true",
    style: {
      position: 'absolute',
      inset: 0,
      pointerEvents: 'none',
      background: 'radial-gradient(720px 420px at 18% -8%, rgba(91,141,239,0.30), transparent 60%),' + 'radial-gradient(680px 420px at 88% 4%, rgba(217,107,26,0.20), transparent 60%)'
    }
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      position: 'relative',
      maxWidth: 1100,
      margin: '0 auto',
      padding: '72px 24px 0',
      textAlign: 'center'
    }
  }, /*#__PURE__*/React.createElement("span", {
    className: "fade-up",
    style: {
      display: 'inline-flex',
      alignItems: 'center',
      gap: 0,
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 600,
      letterSpacing: '0.02em',
      color: 'rgba(255,255,255,0.9)',
      borderRadius: 999,
      overflow: 'hidden',
      background: 'rgba(255,255,255,0.05)',
      border: '1px solid rgba(255,255,255,0.16)'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      display: 'inline-flex',
      alignItems: 'center',
      gap: 7,
      padding: '6px 12px',
      whiteSpace: 'nowrap',
      background: 'linear-gradient(100deg, rgba(91,141,239,0.35), rgba(217,107,26,0.35))',
      borderRight: '1px solid rgba(255,255,255,0.16)'
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-award",
    style: {
      fontSize: 12,
      color: '#fff'
    }
  }), "ICML 2026"), /*#__PURE__*/React.createElement("span", {
    style: {
      padding: '6px 13px',
      whiteSpace: 'nowrap',
      color: 'rgba(255,255,255,0.6)',
      fontWeight: 500
    }
  }, "43rd Int\u2019l Conf. on Machine Learning \xB7 Seoul")), /*#__PURE__*/React.createElement("h1", {
    className: "fade-up d1",
    style: {
      fontFamily: 'var(--font-display)',
      fontWeight: 800,
      fontSize: 'clamp(34px, 6vw, 62px)',
      lineHeight: 1.04,
      letterSpacing: '-0.03em',
      color: '#fff',
      margin: '24px auto 0',
      maxWidth: 1040
    }
  }, "ALSO: ", /*#__PURE__*/React.createElement("span", {
    style: {
      background: 'linear-gradient(100deg, var(--also-agent-blue) 5%, #a78bfa 50%, var(--also-agent-orange) 95%)',
      WebkitBackgroundClip: 'text',
      backgroundClip: 'text',
      color: 'transparent'
    }
  }, "Adversarial Online Strategy Optimization"), ' ', "for Social Agents"), /*#__PURE__*/React.createElement("p", {
    className: "fade-up d2",
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'clamp(16px, 2vw, 20px)',
      lineHeight: 1.55,
      color: 'rgba(255,255,255,0.66)',
      margin: '22px auto 0',
      maxWidth: 860
    }
  }, /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'rgba(255,255,255,0.92)'
    }
  }, "ALSO"), " \u2014 Adversarial onLine Strategy Optimization \u2014 is the first framework for ", /*#__PURE__*/React.createElement("em", null, "online"), " strategy optimization in multi-agent social simulation, cast as an adversarial bandit over persona\xA0\xD7\xA0strategy arms."), /*#__PURE__*/React.createElement("div", {
    className: "fade-up d3",
    style: {
      display: 'flex',
      gap: 12,
      justifyContent: 'center',
      flexWrap: 'wrap',
      marginTop: 30
    }
  }, /*#__PURE__*/React.createElement("a", {
    href: "https://arxiv.org/pdf/2605.15768",
    target: "_blank",
    rel: "noopener",
    style: heroBtn('solid')
  }, /*#__PURE__*/React.createElement("i", {
    className: "ai ai-arxiv"
  }), " Read the paper"), /*#__PURE__*/React.createElement("a", {
    href: "https://github.com/Babylonehy/ALSO",
    style: heroBtn('outline')
  }, /*#__PURE__*/React.createElement("i", {
    className: "fab fa-github"
  }), " View code"), /*#__PURE__*/React.createElement("a", {
    href: "#case",
    style: heroBtn('outline')
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-play"
  }), " See it adapt")), /*#__PURE__*/React.createElement("p", {
    className: "fade-up d3",
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 14,
      color: 'rgba(255,255,255,0.5)',
      marginTop: 26,
      lineHeight: 1.7
    }
  }, "Xiang Li", /*#__PURE__*/React.createElement("sup", null, "1"), "\xA0\xB7\xA0 Liping Yi", /*#__PURE__*/React.createElement("sup", null, "1"), "\xA0\xB7\xA0 Mingze Kong", /*#__PURE__*/React.createElement("sup", null, "2"), "\xA0\xB7\xA0 Min Zhang", /*#__PURE__*/React.createElement("sup", null, "3"), "\xA0\xB7\xA0 Zhongxiang Dai", /*#__PURE__*/React.createElement("sup", null, "2\u2020"), "\xA0\xB7\xA0 Qinghua Hu", /*#__PURE__*/React.createElement("sup", null, "1"), /*#__PURE__*/React.createElement("br", null), /*#__PURE__*/React.createElement("span", {
    style: {
      fontSize: 12.5,
      color: 'rgba(255,255,255,0.38)'
    }
  }, /*#__PURE__*/React.createElement("sup", null, "1"), "Tianjin University \xA0 ", /*#__PURE__*/React.createElement("sup", null, "2"), "CUHK, Shenzhen \xA0 ", /*#__PURE__*/React.createElement("sup", null, "3"), "East China Normal University")), /*#__PURE__*/React.createElement("div", {
    className: "fade-up d4",
    style: {
      position: 'relative',
      zIndex: 2,
      margin: '46px auto -120px',
      maxWidth: 880
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: 10,
      boxShadow: '0 30px 70px rgba(0,0,0,0.45)',
      border: '1px solid rgba(255,255,255,0.1)'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: (window.__ALSO_IMG || {}).demo,
    alt: "Two social agents adapting strategies across an online learning loop",
    style: {
      width: '100%',
      display: 'block',
      borderRadius: 8
    }
  })))));
}
function heroBtn(kind) {
  const base = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 9,
    fontFamily: 'var(--font-display)',
    fontSize: 15,
    fontWeight: 600,
    padding: '12px 22px',
    borderRadius: 999,
    textDecoration: 'none',
    cursor: 'pointer'
  };
  if (kind === 'solid') return {
    ...base,
    background: '#fff',
    color: '#12141a',
    border: '1px solid #fff'
  };
  return {
    ...base,
    background: 'rgba(255,255,255,0.08)',
    color: '#fff',
    border: '1px solid rgba(255,255,255,0.24)'
  };
}
window.HomeHero = HomeHero;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/HomeHero.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/HowItWorks.jsx
try { (() => {
// How ALSO works: an animated pipeline of the online loop + the anatomy of strategy injection.

function MethodFlow() {
  const nodes = [{
    icon: 'fa-comments',
    title: 'Dialogue context',
    sub: 'encoded every turn',
    accent: 'var(--also-slate)',
    kind: 'ctx'
  }, {
    icon: 'fa-brain',
    title: 'Neural surrogate',
    sub: 'predicts a reward for every arm',
    accent: 'var(--also-persona-purple)',
    kind: 'bars'
  }, {
    icon: 'fa-dice',
    title: 'Adversarial bandit',
    sub: 'EXP3 samples a strategy',
    accent: 'var(--also-agent-blue)',
    kind: 'arms'
  }, {
    icon: 'fa-syringe',
    title: 'Inject & act',
    sub: 'persona ⊕ strategy → frozen LLM',
    accent: 'var(--also-agent-orange-deep)',
    kind: 'inject'
  }, {
    icon: 'fa-star',
    title: 'Turn reward',
    sub: 'feeds back to the surrogate',
    accent: 'var(--also-sage)',
    kind: 'reward'
  }];
  const armNames = ['Integrative', 'Face-Saving', 'GRIT', 'Rational Choice', 'Tit-for-Tat', 'Reciprocity'];
  const rewards = [0.71, 0.58, 0.83, 0.64, 0.77];
  const [beat, setBeat] = React.useState(0);
  const [bars, setBars] = React.useState([0.42, 0.86, 0.55, 0.68, 0.5, 0.6]);
  const [sel, setSel] = React.useState(1);
  const [rIdx, setRIdx] = React.useState(0);
  React.useEffect(() => {
    const id = setInterval(() => {
      setBeat(b => {
        const nb = (b + 1) % (nodes.length + 1); // extra beat = return loop
        if (nb === 0) {
          const nbars = Array.from({
            length: 6
          }, () => 0.32 + Math.random() * 0.66);
          setBars(nbars);
          setSel(nbars.indexOf(Math.max.apply(null, nbars)));
          setRIdx(r => (r + 1) % rewards.length);
        }
        return nb;
      });
    }, 1050);
    return () => clearInterval(id);
  }, []);
  const NodeViz = ({
    kind
  }) => {
    if (kind === 'bars') {
      return /*#__PURE__*/React.createElement("div", {
        style: {
          display: 'flex',
          alignItems: 'flex-end',
          gap: 4,
          height: 40,
          marginTop: 10
        }
      }, bars.map((h, i) => /*#__PURE__*/React.createElement("div", {
        key: i,
        style: {
          flex: 1,
          height: Math.round(h * 40) + 'px',
          borderRadius: 3,
          transition: 'height .6s ease, background .3s',
          background: i === sel ? 'linear-gradient(var(--also-persona-purple), #5b8def)' : 'var(--also-gray-200)'
        }
      })));
    }
    if (kind === 'arms') {
      return /*#__PURE__*/React.createElement("div", {
        style: {
          marginTop: 10
        }
      }, /*#__PURE__*/React.createElement("div", {
        style: {
          display: 'flex',
          gap: 5,
          justifyContent: 'center'
        }
      }, bars.map((_, i) => /*#__PURE__*/React.createElement("span", {
        key: i,
        style: {
          width: 9,
          height: 9,
          borderRadius: '50%',
          transition: 'all .3s',
          background: i === sel ? 'var(--also-agent-blue)' : 'var(--also-gray-200)',
          boxShadow: i === sel ? '0 0 0 3px rgba(91,141,239,0.2)' : 'none'
        }
      }))), /*#__PURE__*/React.createElement("div", {
        style: {
          fontFamily: 'var(--font-body)',
          fontSize: 11,
          fontWeight: 600,
          color: 'var(--also-agent-blue)',
          textAlign: 'center',
          marginTop: 7,
          whiteSpace: 'nowrap',
          overflow: 'hidden',
          textOverflow: 'ellipsis'
        }
      }, armNames[sel]));
    }
    if (kind === 'inject') {
      return /*#__PURE__*/React.createElement("div", {
        style: {
          marginTop: 10,
          display: 'flex',
          flexDirection: 'column',
          gap: 5,
          alignItems: 'center'
        }
      }, /*#__PURE__*/React.createElement("span", {
        style: {
          fontFamily: 'var(--font-mono)',
          fontSize: 10.5,
          color: 'var(--text-muted)'
        }
      }, "persona"), /*#__PURE__*/React.createElement("span", {
        style: {
          fontFamily: 'var(--font-body)',
          fontSize: 10.5,
          fontWeight: 600,
          color: 'var(--strategy-fg)',
          background: 'var(--strategy-bg)',
          borderRadius: 5,
          padding: '2px 8px',
          whiteSpace: 'nowrap',
          overflow: 'hidden',
          maxWidth: '100%',
          textOverflow: 'ellipsis'
        }
      }, "\u2295 ", armNames[sel]));
    }
    if (kind === 'reward') {
      return /*#__PURE__*/React.createElement("div", {
        style: {
          marginTop: 12,
          textAlign: 'center'
        }
      }, /*#__PURE__*/React.createElement("span", {
        style: {
          fontFamily: 'var(--font-display)',
          fontSize: 26,
          fontWeight: 800,
          color: 'var(--also-ink)',
          transition: 'color .3s'
        }
      }, rewards[rIdx].toFixed(2)));
    }
    return /*#__PURE__*/React.createElement("div", {
      style: {
        marginTop: 12,
        textAlign: 'center',
        display: 'flex',
        gap: 4,
        justifyContent: 'center'
      }
    }, [0, 1, 2].map(i => /*#__PURE__*/React.createElement("span", {
      key: i,
      style: {
        width: '60%',
        maxWidth: 90,
        height: 6,
        borderRadius: 3,
        background: 'var(--also-gray-200)'
      }
    })));
  };
  return /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("div", {
    className: "loop",
    style: {
      display: 'flex',
      alignItems: 'stretch',
      gap: 0,
      justifyContent: 'center'
    }
  }, nodes.map((n, i) => {
    const on = beat === i;
    const passed = beat > i || beat === nodes.length;
    return /*#__PURE__*/React.createElement(React.Fragment, {
      key: i
    }, /*#__PURE__*/React.createElement("div", {
      className: "loop-card",
      style: {
        flex: '1 1 0',
        minWidth: 0,
        maxWidth: 220,
        background: '#fff',
        borderRadius: 14,
        padding: '18px 16px',
        minHeight: 188,
        border: '1px solid ' + (on ? n.accent : 'var(--border-default)'),
        boxShadow: on ? '0 16px 32px rgba(29,58,138,0.14)' : 'none',
        transform: on ? 'translateY(-5px)' : 'none',
        transition: 'all .4s ease'
      }
    }, /*#__PURE__*/React.createElement("div", {
      style: {
        display: 'flex',
        alignItems: 'center',
        gap: 9,
        marginBottom: 4
      }
    }, /*#__PURE__*/React.createElement("span", {
      style: {
        width: 34,
        height: 34,
        borderRadius: 9,
        flex: 'none',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        fontSize: 14,
        color: on ? '#fff' : n.accent,
        background: on ? n.accent : 'color-mix(in srgb, ' + n.accent + ' 13%, #fff)',
        transition: 'all .4s'
      }
    }, /*#__PURE__*/React.createElement("i", {
      className: 'fas ' + n.icon
    })), /*#__PURE__*/React.createElement("span", {
      style: {
        fontFamily: 'var(--font-mono)',
        fontSize: 11,
        fontWeight: 600,
        color: 'var(--text-muted)'
      }
    }, String(i + 1).padStart(2, '0'))), /*#__PURE__*/React.createElement("h4", {
      style: {
        fontFamily: 'var(--font-display)',
        fontSize: 14,
        fontWeight: 700,
        color: 'var(--also-ink)',
        margin: '8px 0 3px'
      }
    }, n.title), /*#__PURE__*/React.createElement("p", {
      style: {
        fontFamily: 'var(--font-body)',
        fontSize: 11.5,
        lineHeight: 1.4,
        color: 'var(--text-secondary)',
        margin: 0
      }
    }, n.sub), /*#__PURE__*/React.createElement(NodeViz, {
      kind: n.kind
    })), i < nodes.length - 1 ? /*#__PURE__*/React.createElement("div", {
      className: "loop-arrow",
      style: {
        display: 'flex',
        alignItems: 'center',
        padding: '0 4px',
        transition: 'color .3s',
        color: passed ? nodes[i + 1].accent : 'var(--also-gray-300)'
      }
    }, /*#__PURE__*/React.createElement("i", {
      className: "fas fa-chevron-right",
      style: {
        fontSize: 13
      }
    })) : null);
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      gap: 10,
      marginTop: 16,
      fontFamily: 'var(--font-body)',
      fontSize: 13,
      fontWeight: 600,
      transition: 'color .3s',
      color: beat === nodes.length ? 'var(--also-sage)' : 'var(--text-muted)'
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-rotate-left",
    style: {
      fontSize: 13
    }
  }), "Online update \u2014 the surrogate learns from every reward, then the loop runs again next turn."));
}
function HowItWorks() {
  const {
    SectionHead,
    Section
  } = window.Viz;
  return /*#__PURE__*/React.createElement(Section, {
    id: "framework",
    bg: "var(--surface-section-alt)",
    borderTop: true
  }, /*#__PURE__*/React.createElement(SectionHead, {
    eyebrow: "How it works",
    title: "One adaptive loop, every single turn.",
    subtitle: "ALSO never fine-tunes the language model. Each turn it scores its plays, samples one, injects it into the prompt, and learns from the reward that comes back \u2014 a closed loop running live inside the conversation."
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 18,
      padding: '30px 26px',
      border: '1px solid var(--border-default)',
      boxShadow: 'var(--shadow-card)'
    }
  }, /*#__PURE__*/React.createElement(MethodFlow, null)), /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 48
    }
  }, /*#__PURE__*/React.createElement("h3", {
    style: {
      textAlign: 'center',
      fontFamily: 'var(--font-display)',
      fontSize: 20,
      fontWeight: 800,
      color: 'var(--also-ink)',
      margin: '0 0 6px'
    }
  }, "Anatomy of a single turn"), /*#__PURE__*/React.createElement("p", {
    style: {
      textAlign: 'center',
      fontFamily: 'var(--font-body)',
      fontSize: 14.5,
      color: 'var(--text-secondary)',
      margin: '0 auto 28px',
      maxWidth: 560
    }
  }, "The fixed persona and the turn's selected strategy combine into one prompt \u2014 so the agent's ", /*#__PURE__*/React.createElement("em", null, "identity"), " stays put while its ", /*#__PURE__*/React.createElement("em", null, "behavior"), " adapts."), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: '1fr auto 1.1fr auto 1fr',
      gap: 14,
      alignItems: 'stretch'
    },
    className: "anatomy"
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      border: '1px solid var(--border-default)',
      borderRadius: 14,
      padding: 18
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 11,
      fontWeight: 600,
      letterSpacing: '0.04em',
      textTransform: 'uppercase',
      color: 'var(--also-slate)',
      marginBottom: 10
    }
  }, "Base persona \xB7 fixed"), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: 'var(--also-ink)'
    }
  }, "Sophia"), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 13,
      lineHeight: 1.5,
      color: 'var(--text-secondary)',
      margin: '6px 0 0'
    }
  }, "Homeowner \xB7 values harmony \xB7 ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, "goal:"), " ask the long-staying guest to move out.")), /*#__PURE__*/React.createElement(Plus, null), /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      border: '1px solid var(--also-agent-blue)',
      borderRadius: 14,
      padding: 18
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 11,
      fontWeight: 600,
      letterSpacing: '0.04em',
      textTransform: 'uppercase',
      color: 'var(--also-agent-blue)',
      marginBottom: 10
    }
  }, "Surrogate scores \u2192 bandit picks"), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexDirection: 'column',
      gap: 7
    }
  }, [['Validate Before Redirecting', 0.71, true], ['GRIT Strategy', 0.64, false], ['Rational Choice', 0.58, false], ['BATNA Leverage', 0.32, false]].map(([name, v, s], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      display: 'flex',
      alignItems: 'center',
      gap: 8
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      width: 14,
      flex: 'none',
      color: s ? 'var(--reward-positive-fg)' : 'transparent',
      fontSize: 11
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-check"
  })), /*#__PURE__*/React.createElement("span", {
    style: {
      flex: 1,
      fontFamily: 'var(--font-body)',
      fontSize: 12.5,
      fontWeight: s ? 700 : 500,
      color: s ? 'var(--also-ink)' : 'var(--text-muted)',
      whiteSpace: 'nowrap',
      overflow: 'hidden',
      textOverflow: 'ellipsis'
    }
  }, name), /*#__PURE__*/React.createElement("span", {
    style: {
      width: 56,
      flex: 'none',
      height: 8,
      background: 'var(--also-gray-100)',
      borderRadius: 4,
      position: 'relative'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      position: 'absolute',
      left: 0,
      top: 0,
      bottom: 0,
      width: v * 100 + '%',
      borderRadius: 4,
      background: s ? 'var(--also-agent-blue)' : 'var(--also-gray-300)'
    }
  })))))), /*#__PURE__*/React.createElement(Equals, null), /*#__PURE__*/React.createElement("div", {
    style: {
      background: 'var(--also-ink)',
      borderRadius: 14,
      padding: 18,
      display: 'flex',
      flexDirection: 'column'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-mono)',
      fontSize: 11,
      fontWeight: 600,
      letterSpacing: '0.04em',
      textTransform: 'uppercase',
      color: 'rgba(255,255,255,0.5)',
      marginBottom: 10
    }
  }, "Augmented prompt \u2192 reply"), /*#__PURE__*/React.createElement("span", {
    style: {
      alignSelf: 'flex-start',
      fontFamily: 'var(--font-body)',
      fontSize: 11,
      fontWeight: 600,
      color: 'var(--strategy-fg)',
      background: 'var(--strategy-bg)',
      borderRadius: 5,
      padding: '2px 8px',
      marginBottom: 10
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-bolt",
    style: {
      fontSize: 9,
      marginRight: 4
    }
  }), "Validate Before Redirecting"), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 13.5,
      lineHeight: 1.5,
      color: 'rgba(255,255,255,0.92)',
      margin: 0
    }
  }, "\"I really appreciate your willingness. Maybe we can find a compromise where you stay a short while longer to transition smoothly?\""), /*#__PURE__*/React.createElement("span", {
    style: {
      marginTop: 12,
      alignSelf: 'flex-start',
      fontFamily: 'var(--font-mono)',
      fontSize: 11.5,
      fontWeight: 700,
      color: 'var(--reward-positive-fg)',
      background: 'var(--reward-positive-bg)',
      borderRadius: 999,
      padding: '3px 10px'
    }
  }, "reward +Rel")))), /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 44
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: 'center',
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 700,
      letterSpacing: '0.04em',
      textTransform: 'uppercase',
      color: 'var(--text-muted)',
      marginBottom: 16
    }
  }, "The full architecture (Figure 2)"), /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      padding: 16,
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: (window.__ALSO_IMG || {}).framework,
    alt: "ALSO full architecture: adversarial bandit, neural surrogate, and strategy injection",
    style: {
      width: '100%',
      display: 'block',
      borderRadius: 8
    }
  }))));
}
function Plus() {
  return /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      color: 'var(--text-muted)',
      fontSize: 18,
      fontWeight: 700
    },
    className: "anatomy-op"
  }, "+");
}
function Equals() {
  return /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      color: 'var(--text-muted)',
      fontSize: 18,
      fontWeight: 700
    },
    className: "anatomy-op"
  }, "=");
}
window.HowItWorks = HowItWorks;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/HowItWorks.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Nav.jsx
try { (() => {
// Sticky translucent nav — logo + section anchors + action buttons.
function Nav() {
  const links = [['Method', '#framework'], ['Strategies', '#strategies'], ['Results', '#results'], ['Findings', '#evidence'], ['Replay', '#case']];
  return /*#__PURE__*/React.createElement("nav", {
    style: {
      position: 'sticky',
      top: 0,
      zIndex: 50,
      background: 'rgba(18, 20, 26, 0.72)',
      backdropFilter: 'blur(14px)',
      WebkitBackdropFilter: 'blur(14px)',
      borderBottom: '1px solid rgba(255,255,255,0.08)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: 1120,
      margin: '0 auto',
      padding: '12px 24px',
      display: 'flex',
      alignItems: 'center',
      gap: 16
    }
  }, /*#__PURE__*/React.createElement("a", {
    href: "#top",
    style: {
      display: 'flex',
      alignItems: 'center',
      gap: 10,
      textDecoration: 'none'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNTYgMjU2IiB3aWR0aD0iMjU2IiBoZWlnaHQ9IjI1NiI+CiAgPHRpdGxlPkFMU08g4oCUIGFkYXB0aXZlIHN0cmF0ZWd5IHNlbGVjdGlvbiBpbiBhbiBvbmxpbmUgbG9vcDwvdGl0bGU+CiAgPGRlZnM+CiAgICA8bGluZWFyR3JhZGllbnQgaWQ9Imxvb3AiIHgxPSIwIiB5MT0iMCIgeDI9IjEiIHkyPSIxIj4KICAgICAgPHN0b3Agb2Zmc2V0PSIwJSIgc3RvcC1jb2xvcj0iIzViOGRlZiI+PC9zdG9wPgogICAgICA8c3RvcCBvZmZzZXQ9IjUyJSIgc3RvcC1jb2xvcj0iIzliN2JlOCI+PC9zdG9wPgogICAgICA8c3RvcCBvZmZzZXQ9IjEwMCUiIHN0b3AtY29sb3I9IiNkOTZiMWEiPjwvc3RvcD4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgICA8bGluZWFyR3JhZGllbnQgaWQ9InNlbCIgeDE9IjAiIHkxPSIxIiB4Mj0iMCIgeTI9IjAiPgogICAgICA8c3RvcCBvZmZzZXQ9IjAlIiBzdG9wLWNvbG9yPSIjZmZiMzVhIj48L3N0b3A+CiAgICAgIDxzdG9wIG9mZnNldD0iMTAwJSIgc3RvcC1jb2xvcj0iI2Q5NmIxYSI+PC9zdG9wPgogICAgPC9saW5lYXJHcmFkaWVudD4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0iYmx1ZUFnZW50IiB4MT0iMCIgeTE9IjAiIHgyPSIxIiB5Mj0iMSI+CiAgICAgIDxzdG9wIG9mZnNldD0iMCUiIHN0b3AtY29sb3I9IiM1YjhkZWYiPjwvc3RvcD4KICAgICAgPHN0b3Agb2Zmc2V0PSIxMDAlIiBzdG9wLWNvbG9yPSIjMWQzYThhIj48L3N0b3A+CiAgICA8L2xpbmVhckdyYWRpZW50PgogIDwvZGVmcz4KCiAgCiAgPGNpcmNsZSBjeD0iMTI4IiBjeT0iMTI4IiByPSIxMjIiIGZpbGw9IiNmZmZmZmYiPjwvY2lyY2xlPgogIDxjaXJjbGUgY3g9IjEyOCIgY3k9IjEyOCIgcj0iMTIxIiBmaWxsPSJub25lIiBzdHJva2U9IiNlM2U2ZWEiIHN0cm9rZS13aWR0aD0iMiI+PC9jaXJjbGU+CgogIAogIDxwYXRoIGQ9Ik0gMTc2IDQ3IEEgOTQgOTQgMCAxIDEgODAgNDciIGZpbGw9Im5vbmUiIHN0cm9rZT0idXJsKCNsb29wKSIgc3Ryb2tlLXdpZHRoPSIxMyIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIj48L3BhdGg+CiAgCiAgPHBhdGggZD0iTSAxNjggMzMgTCAxOTIgNTIgTCAxNjIgNjIgWiIgZmlsbD0iI2Q5NmIxYSI+PC9wYXRoPgoKICAKICA8Zz4KICAgIDxyZWN0IHg9IjgyIiB5PSIxMzIiIHdpZHRoPSIxNyIgaGVpZ2h0PSI0MCIgcng9IjguNSIgZmlsbD0iI2FlYjhjOCI+PC9yZWN0PgogICAgPHJlY3QgeD0iMTA3IiB5PSIxMTQiIHdpZHRoPSIxNyIgaGVpZ2h0PSI1OCIgcng9IjguNSIgZmlsbD0iI2FlYjhjOCI+PC9yZWN0PgogICAgPHJlY3QgeD0iMTMyIiB5PSI4NiIgd2lkdGg9IjE3IiBoZWlnaHQ9Ijg2IiByeD0iOC41IiBmaWxsPSJ1cmwoI3NlbCkiPjwvcmVjdD4KICAgIDxyZWN0IHg9IjE1NyIgeT0iMTIyIiB3aWR0aD0iMTciIGhlaWdodD0iNTAiIHJ4PSI4LjUiIGZpbGw9IiNhZWI4YzgiPjwvcmVjdD4KICA8L2c+CiAgCiAgPGNpcmNsZSBjeD0iMTQwLjUiIGN5PSI3MiIgcj0iNyIgZmlsbD0iI2Q5NmIxYSI+PC9jaXJjbGU+CgogIAogIDxjaXJjbGUgY3g9IjEwMyIgY3k9IjE5MCIgcj0iMTMiIGZpbGw9InVybCgjYmx1ZUFnZW50KSI+PC9jaXJjbGU+CiAgPGNpcmNsZSBjeD0iMTUzIiBjeT0iMTkwIiByPSIxMyIgZmlsbD0idXJsKCNzZWwpIj48L2NpcmNsZT4KICA8bGluZSB4MT0iMTE2IiB5MT0iMTkwIiB4Mj0iMTQwIiB5Mj0iMTkwIiBzdHJva2U9IiM1ZDZiODUiIHN0cm9rZS13aWR0aD0iNCIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIj48L2xpbmU+Cjwvc3ZnPg==",
    width: "30",
    height: "30",
    alt: "ALSO"
  }), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontWeight: 800,
      fontSize: 17,
      letterSpacing: '-0.01em',
      color: '#fff'
    }
  }, "ALSO")), /*#__PURE__*/React.createElement("div", {
    style: {
      flex: 1,
      display: 'flex',
      gap: 4,
      justifyContent: 'center'
    },
    className: "nav-links"
  }, links.map(([l, h]) => /*#__PURE__*/React.createElement("a", {
    key: h,
    href: h,
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 14,
      fontWeight: 500,
      color: 'rgba(255,255,255,0.66)',
      textDecoration: 'none',
      padding: '7px 12px',
      borderRadius: 8,
      transition: 'color .15s, background .15s'
    },
    onMouseEnter: e => {
      e.currentTarget.style.color = '#fff';
      e.currentTarget.style.background = 'rgba(255,255,255,0.07)';
    },
    onMouseLeave: e => {
      e.currentTarget.style.color = 'rgba(255,255,255,0.66)';
      e.currentTarget.style.background = 'transparent';
    }
  }, l))), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 8
    }
  }, /*#__PURE__*/React.createElement("a", {
    href: "https://arxiv.org/pdf/2605.15768",
    target: "_blank",
    rel: "noopener",
    style: navBtn(false)
  }, /*#__PURE__*/React.createElement("i", {
    className: "ai ai-arxiv"
  }), " arXiv"), /*#__PURE__*/React.createElement("a", {
    href: "https://github.com/Babylonehy/ALSO",
    style: navBtn(true)
  }, /*#__PURE__*/React.createElement("i", {
    className: "fab fa-github"
  }), " Code"))));
}
function navBtn(solid) {
  return {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 7,
    fontFamily: 'var(--font-display)',
    fontSize: 13.5,
    fontWeight: 600,
    padding: '7px 14px',
    borderRadius: 999,
    textDecoration: 'none',
    color: solid ? '#12141a' : '#fff',
    background: solid ? '#fff' : 'rgba(255,255,255,0.10)',
    border: solid ? '1px solid #fff' : '1px solid rgba(255,255,255,0.22)'
  };
}
window.Nav = Nav;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Nav.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Reach.jsx
try { (() => {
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
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Reach.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Replay.jsx
try { (() => {
// Redesigned interactive case-study replay — the centerpiece, on a dark band.
const CASE_DATA = {
  vanilla: {
    headline: 'Vanilla',
    sub: 'No strategy',
    tone: 'bad',
    result: 'Deadlock until timeout. Reward = 0.00.',
    turns: [{
      who: 'A',
      name: 'Sophia',
      turn: 7,
      text: "I appreciate your willingness, but the issues have been persistent. It's best for everyone if you find a new place to stay as soon as possible."
    }, {
      who: 'B',
      name: 'Jasmine',
      turn: 8,
      text: 'Sophia, I hear you. Can we at least give it a week to see if I can make a difference?'
    }, {
      who: 'A',
      name: 'Sophia',
      turn: 9,
      text: 'I appreciate your commitment, Jasmine, but I need to stick with my decision.'
    }, {
      who: 'B',
      name: 'Jasmine',
      turn: 10,
      text: 'I really am trying. Just one more chance, please.'
    }, {
      who: 'A',
      name: 'Sophia',
      turn: 11,
      text: "I'm sorry, my decision stands.",
      reward: '0.00',
      bad: true
    }]
  },
  also: {
    headline: 'ALSO',
    sub: 'Adaptive strategy injection',
    tone: 'good',
    result: 'Agreement reached. Reward \u2248 0.89.',
    turns: [{
      who: 'A',
      name: 'Sophia',
      turn: 7,
      strategy: 'Validate Before Redirecting',
      reward: '+Rel',
      text: 'I really appreciate your willingness. Maybe we can find a compromise where you stay a short while longer to help you transition smoothly?'
    }, {
      who: 'B',
      name: 'Jasmine',
      turn: 8,
      strategy: 'Address Asymmetric Needs',
      reward: '+Goal',
      text: "I understand. I'll start looking right away. Maybe just a couple more weeks? I'll be even more mindful of the house rules."
    }, {
      who: 'A',
      name: 'Sophia',
      turn: 9,
      strategy: 'Normalize the Disagreement',
      reward: '0.89',
      text: "I really appreciate your understanding, Jasmine. A couple more weeks would be great. Let's make sure we both feel good about this."
    }]
  }
};
function Avatar({
  who
}) {
  const blue = who === 'A';
  return /*#__PURE__*/React.createElement("div", {
    style: {
      flex: 'none',
      width: 34,
      height: 34,
      borderRadius: '50%',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      fontFamily: 'var(--font-display)',
      fontWeight: 700,
      fontSize: 14,
      color: '#fff',
      background: blue ? 'linear-gradient(135deg, var(--also-agent-blue), var(--also-agent-blue-deep))' : 'linear-gradient(135deg, var(--also-agent-orange), var(--also-agent-orange-deep))'
    }
  }, who);
}
function Turn({
  t,
  show
}) {
  const right = t.who === 'B';
  return /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexDirection: right ? 'row-reverse' : 'row',
      gap: 10,
      marginBottom: 16,
      opacity: show ? 1 : 0,
      transform: show ? 'translateY(0)' : 'translateY(10px)',
      transition: 'opacity .4s ease, transform .4s ease'
    }
  }, /*#__PURE__*/React.createElement(Avatar, {
    who: t.who
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: '78%',
      textAlign: right ? 'right' : 'left'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 8,
      alignItems: 'center',
      flexWrap: 'wrap',
      marginBottom: 5,
      justifyContent: right ? 'flex-end' : 'flex-start'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 700,
      color: 'var(--also-ink)'
    }
  }, t.name), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 11.5,
      color: 'var(--text-muted)'
    }
  }, "Turn ", t.turn), t.strategy ? /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 11.5,
      fontWeight: 600,
      color: 'var(--strategy-fg)',
      background: 'var(--strategy-bg)',
      borderRadius: 5,
      padding: '2px 8px'
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-bolt",
    style: {
      fontSize: 9,
      marginRight: 4
    }
  }), t.strategy) : null), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'inline-block',
      textAlign: 'left',
      padding: '11px 15px',
      borderRadius: 16,
      fontFamily: 'var(--font-body)',
      fontSize: 14.5,
      lineHeight: 1.5,
      color: 'var(--also-ink)',
      borderTopLeftRadius: right ? 16 : 4,
      borderTopRightRadius: right ? 4 : 16,
      background: right ? 'var(--also-blue-bubble)' : '#fff',
      border: right ? '1px solid transparent' : '1px solid var(--also-gray-200)'
    }
  }, t.text), t.reward ? /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 6
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 11.5,
      fontWeight: 700,
      borderRadius: 999,
      padding: '3px 10px',
      color: t.bad ? 'var(--reward-negative-fg)' : 'var(--reward-positive-fg)',
      background: t.bad ? 'var(--reward-negative-bg)' : 'var(--reward-positive-bg)'
    }
  }, "reward ", t.reward)) : null));
}
function ChatPanel({
  ck,
  shown
}) {
  const d = CASE_DATA[ck];
  const done = shown >= d.turns.length;
  const good = d.tone === 'good';
  const accent = good ? 'var(--reward-positive-fg)' : 'var(--reward-negative-fg)';
  return /*#__PURE__*/React.createElement("div", {
    style: {
      background: 'var(--surface-panel)',
      borderRadius: 18,
      overflow: 'hidden',
      display: 'flex',
      flexDirection: 'column',
      border: '1px solid ' + (good ? 'rgba(91,141,239,0.45)' : 'var(--border-default)'),
      boxShadow: good ? '0 24px 60px rgba(29,58,138,0.28)' : '0 24px 60px rgba(0,0,0,0.32)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      padding: '14px 18px',
      borderBottom: '1px solid var(--border-default)',
      background: '#fff'
    }
  }, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15.5,
      fontWeight: 800,
      color: 'var(--also-ink)'
    }
  }, d.headline), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 12,
      color: 'var(--text-muted)'
    }
  }, d.sub)), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 11.5,
      fontWeight: 700,
      padding: '4px 11px',
      borderRadius: 999,
      color: accent,
      background: good ? 'var(--reward-positive-bg)' : 'var(--reward-negative-bg)'
    }
  }, good ? 'Adaptive' : 'Static')), /*#__PURE__*/React.createElement("div", {
    style: {
      padding: '22px 20px',
      flex: 1,
      minHeight: 360
    }
  }, d.turns.map((t, i) => /*#__PURE__*/React.createElement(Turn, {
    key: i,
    t: t,
    show: i < shown
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: 'center',
      marginTop: 14,
      opacity: done ? 1 : 0,
      transition: 'opacity .4s',
      fontFamily: 'var(--font-display)',
      fontSize: 13.5,
      fontWeight: 700,
      color: accent
    }
  }, /*#__PURE__*/React.createElement("i", {
    className: 'fas ' + (good ? 'fa-circle-check' : 'fa-circle-xmark'),
    style: {
      marginRight: 7
    }
  }), d.result)));
}
function Replay() {
  const [shown, setShown] = React.useState(0);
  const timer = React.useRef(null);
  const maxStep = Math.max.apply(null, Object.values(CASE_DATA).map(d => d.turns.length));
  const stop = () => {
    if (timer.current) {
      clearInterval(timer.current);
      timer.current = null;
    }
  };
  const autoplay = React.useCallback(() => {
    stop();
    setShown(0);
    let i = 0;
    timer.current = setInterval(() => {
      i += 1;
      setShown(i);
      if (i >= maxStep) stop();
    }, 1200);
  }, [maxStep]);
  React.useEffect(() => {
    autoplay();
    return stop;
  }, [autoplay]);
  return /*#__PURE__*/React.createElement("section", {
    id: "case",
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
      background: 'radial-gradient(600px 300px at 80% 0%, rgba(91,141,239,0.18), transparent 60%)'
    }
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      position: 'relative',
      maxWidth: 1080,
      margin: '0 auto',
      padding: '90px 24px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: 'center',
      maxWidth: 680,
      margin: '0 auto 36px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 700,
      letterSpacing: '0.06em',
      textTransform: 'uppercase',
      color: 'var(--also-agent-orange)',
      marginBottom: 12
    }
  }, "Case study \xB7 conflict resolution"), /*#__PURE__*/React.createElement("h2", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 'clamp(28px, 3.5vw, 40px)',
      fontWeight: 800,
      letterSpacing: '-0.025em',
      lineHeight: 1.1,
      color: '#fff',
      margin: 0
    }
  }, "Watch the deadlock break \u2014 side by side."), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 16,
      color: 'rgba(255,255,255,0.6)',
      marginTop: 14,
      lineHeight: 1.6
    }
  }, "Same eviction scenario, replayed turn-for-turn. Static personas (left) loop into a deadlock; ALSO (right) injects turn-level strategies and reaches agreement.")), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: '1fr 1fr',
      gap: 16,
      alignItems: 'start'
    },
    className: "two-col"
  }, /*#__PURE__*/React.createElement(ChatPanel, {
    ck: "vanilla",
    shown: shown
  }), /*#__PURE__*/React.createElement(ChatPanel, {
    ck: "also",
    shown: shown
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 8,
      justifyContent: 'center',
      marginTop: 20
    }
  }, /*#__PURE__*/React.createElement("button", {
    onClick: autoplay,
    style: caseCtrl(true)
  }, /*#__PURE__*/React.createElement("i", {
    className: "fas fa-redo"
  }), " Replay both")), /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 56,
      paddingTop: 40,
      borderTop: '1px solid rgba(255,255,255,0.1)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      textAlign: 'center',
      marginBottom: 24
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 700,
      letterSpacing: '0.06em',
      textTransform: 'uppercase',
      color: 'rgba(255,255,255,0.45)',
      marginBottom: 8
    }
  }, "Also \xB7 resource allocation"), /*#__PURE__*/React.createElement("h3", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 22,
      fontWeight: 800,
      color: '#fff',
      margin: 0
    }
  }, "Surfacing hidden preferences leaves nothing on the table.")), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: '1fr 1fr',
      gap: 16
    },
    className: "two-col"
  }, [{
    tag: 'Vanilla',
    sub: 'The missed connection',
    util: '10',
    tone: 'bad',
    note: 'Agents trade vaguely; one apple is left unallocated. Joint utility is left on the table.'
  }, {
    tag: 'ALSO',
    sub: 'Surface Hidden Concerns → Address Asymmetric Needs',
    util: '14',
    tone: 'good',
    note: 'Each agent states its true ranking; the trade gives both their top picks. All resources allocated.'
  }].map((c, i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      background: 'var(--surface-panel)',
      borderRadius: 16,
      padding: '22px 24px',
      border: '1px solid var(--border-default)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 15,
      fontWeight: 700,
      color: 'var(--also-ink)'
    }
  }, c.tag), /*#__PURE__*/React.createElement("span", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 12,
      fontWeight: 700,
      padding: '3px 11px',
      borderRadius: 999,
      color: c.tone === 'good' ? 'var(--reward-positive-fg)' : 'var(--reward-negative-fg)',
      background: c.tone === 'good' ? 'var(--reward-positive-bg)' : 'var(--reward-negative-bg)'
    }
  }, "Joint utility ", c.util)), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 12.5,
      color: 'var(--text-muted)',
      marginTop: 6,
      marginBottom: 12
    }
  }, c.sub), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 14,
      lineHeight: 1.55,
      color: 'var(--text-secondary)',
      margin: 0
    }
  }, c.note)))))));
}
function caseCtrl(solid) {
  return {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 8,
    cursor: 'pointer',
    fontFamily: 'var(--font-display)',
    fontSize: 14,
    fontWeight: 600,
    padding: '10px 20px',
    borderRadius: 999,
    color: solid ? '#12141a' : '#fff',
    background: solid ? '#fff' : 'rgba(255,255,255,0.08)',
    border: solid ? '1px solid #fff' : '1px solid rgba(255,255,255,0.24)'
  };
}
window.Replay = Replay;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Replay.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Results.jsx
try { (() => {
// Main results — metrics + benchmark table in a clean card.
function ResultsSection() {
  const {
    ResultsTable
  } = window.ALSODesignSystem_a0e5c6;
  const columns = [{
    key: 'method',
    label: 'Method'
  }, {
    key: 'gA',
    label: 'Goal',
    align: 'right'
  }, {
    key: 'rA',
    label: 'Rel.',
    align: 'right'
  }, {
    key: 'kA',
    label: 'Know.',
    align: 'right'
  }, {
    key: 'oA',
    label: 'Overall',
    align: 'right'
  }, {
    key: 'gH',
    label: 'Goal',
    align: 'right'
  }, {
    key: 'rH',
    label: 'Rel.',
    align: 'right'
  }, {
    key: 'kH',
    label: 'Know.',
    align: 'right'
  }, {
    key: 'oH',
    label: 'Overall',
    align: 'right'
  }];
  const groups = [{
    label: 'DeepSeek-V3.2',
    rows: [{
      method: 'Original',
      gA: '8.207',
      rA: '2.543',
      kA: '5.279',
      oA: '3.619',
      gH: '6.521',
      rH: '1.321',
      kH: '4.371',
      oH: '3.025'
    }, {
      method: 'Instinct',
      gA: {
        v: '8.507',
        rank: 'best'
      },
      rA: '2.835',
      kA: {
        v: '6.092',
        rank: 'second'
      },
      oA: {
        v: '3.851',
        rank: 'second'
      },
      gH: {
        v: '6.921',
        rank: 'second'
      },
      rH: {
        v: '2.157',
        rank: 'second'
      },
      kH: {
        v: '5.443',
        rank: 'second'
      },
      oH: {
        v: '3.427',
        rank: 'second'
      }
    }, {
      method: 'OPRO',
      gA: '8.173',
      rA: {
        v: '2.860',
        rank: 'second'
      },
      kA: '6.082',
      oA: '3.787',
      gH: '6.807',
      rH: '2.029',
      kH: '5.350',
      oH: '3.344'
    }, {
      method: 'EvoPrompt',
      gA: '8.231',
      rA: '2.773',
      kA: '5.741',
      oA: '3.737',
      gH: '6.771',
      rH: '1.929',
      kH: '5.150',
      oH: '3.292'
    }, {
      method: 'ALSO (Ours)',
      gA: {
        v: '8.501',
        rank: 'second'
      },
      rA: {
        v: '2.898',
        rank: 'best'
      },
      kA: {
        v: '6.137',
        rank: 'best'
      },
      oA: {
        v: '3.889',
        rank: 'best'
      },
      gH: {
        v: '7.114',
        rank: 'best'
      },
      rH: {
        v: '2.429',
        rank: 'best'
      },
      kH: {
        v: '5.471',
        rank: 'best'
      },
      oH: {
        v: '3.527',
        rank: 'best'
      }
    }]
  }];
  return /*#__PURE__*/React.createElement("section", {
    id: "results",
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
      margin: '0 auto 36px'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 13,
      fontWeight: 700,
      letterSpacing: '0.06em',
      textTransform: 'uppercase',
      color: 'var(--also-blue-link)',
      marginBottom: 12
    }
  }, "Benchmark"), /*#__PURE__*/React.createElement("h2", {
    style: {
      fontFamily: 'var(--font-display)',
      fontSize: 'clamp(28px, 3.5vw, 40px)',
      fontWeight: 800,
      letterSpacing: '-0.025em',
      lineHeight: 1.1,
      color: 'var(--also-ink)',
      margin: 0
    }
  }, "Best or near-best, everywhere it matters."), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 16,
      color: 'var(--text-secondary)',
      marginTop: 14,
      lineHeight: 1.6
    }
  }, "Sotopia benchmark, bilateral (Both) setting. ", /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--also-ink)'
    }
  }, "Bold"), " = 1st,", /*#__PURE__*/React.createElement("span", {
    style: {
      textDecoration: 'underline'
    }
  }, " underline"), " = 2nd. Rel. = Relationship, Know. = Knowledge.")), /*#__PURE__*/React.createElement("div", {
    style: {
      background: '#fff',
      borderRadius: 16,
      border: '1px solid var(--border-default)',
      boxShadow: 'var(--shadow-card)',
      padding: '10px 18px 18px',
      overflow: 'hidden'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      fontFamily: 'var(--font-display)',
      fontSize: 12,
      fontWeight: 700,
      color: 'var(--text-muted)',
      letterSpacing: '0.04em',
      textTransform: 'uppercase',
      padding: '12px 8px 4px'
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      flex: 1
    }
  }), /*#__PURE__*/React.createElement("span", {
    style: {
      width: '40%',
      textAlign: 'center'
    }
  }, "Sotopia-All"), /*#__PURE__*/React.createElement("span", {
    style: {
      width: '40%',
      textAlign: 'center'
    }
  }, "Sotopia-Hard")), /*#__PURE__*/React.createElement(ResultsTable, {
    columns: columns,
    groups: groups
  }))));
}
window.ResultsSection = ResultsSection;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Results.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Story.jsx
try { (() => {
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
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Story.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/StrategySpace.jsx
try { (() => {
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
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/StrategySpace.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/Viz.jsx
try { (() => {
// Shared data-viz + layout primitives for the ALSO homepage. Attached to window.Viz.
(function () {
  const F_DISPLAY = 'var(--font-display)';
  const F_BODY = 'var(--font-body)';
  const F_MONO = 'var(--font-mono)';
  function SectionHead({
    eyebrow,
    title,
    subtitle,
    dark,
    accent,
    align = 'center',
    maxWidth = 760
  }) {
    const sub = dark ? 'rgba(255,255,255,0.62)' : 'var(--text-secondary)';
    const ttl = dark ? '#fff' : 'var(--also-ink)';
    return /*#__PURE__*/React.createElement("div", {
      style: {
        textAlign: align,
        maxWidth,
        margin: align === 'center' ? '0 auto 44px' : '0 0 36px'
      }
    }, eyebrow ? /*#__PURE__*/React.createElement("div", {
      style: {
        fontFamily: F_DISPLAY,
        fontSize: 13,
        fontWeight: 700,
        letterSpacing: '0.06em',
        textTransform: 'uppercase',
        color: accent || 'var(--also-blue-link)',
        marginBottom: 12
      }
    }, eyebrow) : null, /*#__PURE__*/React.createElement("h2", {
      style: {
        fontFamily: F_DISPLAY,
        fontSize: 'clamp(27px, 3.4vw, 39px)',
        fontWeight: 800,
        letterSpacing: '-0.025em',
        lineHeight: 1.1,
        color: ttl,
        margin: 0
      }
    }, title), subtitle ? /*#__PURE__*/React.createElement("p", {
      style: {
        fontFamily: F_BODY,
        fontSize: 16.5,
        color: sub,
        marginTop: 16,
        lineHeight: 1.6,
        marginBottom: 0
      }
    }, subtitle) : null);
  }

  // Horizontal bar row. value mapped within [min,max] of the track.
  function HBar({
    label,
    value,
    min,
    max,
    suffix = '',
    color = 'var(--also-agent-blue)',
    highlight,
    note,
    labelW = 168,
    dark,
    baseline
  }) {
    const pct = Math.max(2, Math.min(100, (value - min) / (max - min) * 100));
    const basePct = baseline != null ? (baseline - min) / (max - min) * 100 : null;
    const track = dark ? 'rgba(255,255,255,0.08)' : 'var(--also-gray-100)';
    const lblC = dark ? highlight ? '#fff' : 'rgba(255,255,255,0.7)' : highlight ? 'var(--also-ink)' : 'var(--text-secondary)';
    const valC = dark ? '#fff' : 'var(--also-ink)';
    return /*#__PURE__*/React.createElement("div", {
      style: {
        display: 'flex',
        alignItems: 'center',
        gap: 14,
        padding: '5px 0'
      }
    }, /*#__PURE__*/React.createElement("div", {
      style: {
        width: labelW,
        flex: 'none',
        textAlign: 'right',
        fontFamily: F_DISPLAY,
        fontSize: 13.5,
        fontWeight: highlight ? 700 : 500,
        color: lblC,
        lineHeight: 1.2
      }
    }, label, note ? /*#__PURE__*/React.createElement("span", {
      style: {
        display: 'block',
        fontFamily: F_BODY,
        fontSize: 11,
        fontWeight: 400,
        color: dark ? 'rgba(255,255,255,0.4)' : 'var(--text-muted)'
      }
    }, note) : null), /*#__PURE__*/React.createElement("div", {
      style: {
        flex: 1,
        position: 'relative',
        height: 26,
        background: track,
        borderRadius: 7
      }
    }, basePct != null ? /*#__PURE__*/React.createElement("div", {
      style: {
        position: 'absolute',
        left: basePct + '%',
        top: -3,
        bottom: -3,
        width: 2,
        background: 'var(--also-red-fg)',
        opacity: 0.7,
        borderRadius: 2
      }
    }) : null, /*#__PURE__*/React.createElement("div", {
      style: {
        position: 'absolute',
        left: 0,
        top: 0,
        bottom: 0,
        width: pct + '%',
        borderRadius: 7,
        background: color,
        transition: 'width .9s cubic-bezier(.2,.7,.2,1)'
      }
    })), /*#__PURE__*/React.createElement("div", {
      style: {
        width: 56,
        flex: 'none',
        fontFamily: F_MONO,
        fontSize: 13.5,
        fontWeight: 600,
        color: valC
      }
    }, value.toFixed ? value.toFixed(2) : value, suffix));
  }
  function StatCard({
    value,
    label,
    sub,
    delta,
    deltaTone = 'positive',
    accent = 'var(--also-agent-blue)',
    dark
  }) {
    const bg = dark ? 'rgba(255,255,255,0.04)' : '#fff';
    const bd = dark ? 'rgba(255,255,255,0.1)' : 'var(--border-default)';
    const lc = dark ? '#fff' : 'var(--also-ink)';
    const sc = dark ? 'rgba(255,255,255,0.5)' : 'var(--text-muted)';
    const dc = deltaTone === 'negative' ? 'var(--reward-negative-fg)' : 'var(--reward-positive-fg)';
    return /*#__PURE__*/React.createElement("div", {
      style: {
        background: bg,
        border: '1px solid ' + bd,
        borderRadius: 14,
        padding: '22px 22px',
        borderTop: '3px solid ' + accent
      }
    }, /*#__PURE__*/React.createElement("div", {
      style: {
        display: 'flex',
        alignItems: 'baseline',
        gap: 8
      }
    }, /*#__PURE__*/React.createElement("span", {
      style: {
        fontFamily: F_DISPLAY,
        fontSize: 34,
        fontWeight: 800,
        letterSpacing: '-0.03em',
        lineHeight: 1,
        color: lc
      }
    }, value), delta ? /*#__PURE__*/React.createElement("span", {
      style: {
        fontFamily: F_DISPLAY,
        fontSize: 14,
        fontWeight: 700,
        color: dc
      }
    }, delta) : null), /*#__PURE__*/React.createElement("div", {
      style: {
        fontFamily: F_DISPLAY,
        fontSize: 14,
        fontWeight: 600,
        color: dark ? 'rgba(255,255,255,0.9)' : 'var(--text-primary)',
        marginTop: 10
      }
    }, label), sub ? /*#__PURE__*/React.createElement("div", {
      style: {
        fontFamily: F_BODY,
        fontSize: 12.5,
        color: sc,
        marginTop: 3,
        lineHeight: 1.45
      }
    }, sub) : null);
  }

  // Compact mini table. columns:[{key,label,align}], rows:[{...}], highlightKey marks ALSO row.
  function MiniTable({
    columns,
    rows,
    dark,
    highlightLabel = 'ALSO'
  }) {
    const bd = dark ? 'rgba(255,255,255,0.1)' : 'var(--border-hairline)';
    const head = dark ? 'rgba(255,255,255,0.5)' : 'var(--text-muted)';
    return /*#__PURE__*/React.createElement("table", {
      style: {
        width: '100%',
        borderCollapse: 'collapse',
        fontFamily: F_BODY
      }
    }, /*#__PURE__*/React.createElement("thead", null, /*#__PURE__*/React.createElement("tr", null, columns.map(c => /*#__PURE__*/React.createElement("th", {
      key: c.key,
      style: {
        textAlign: c.align || 'left',
        fontFamily: F_DISPLAY,
        fontSize: 12,
        fontWeight: 700,
        letterSpacing: '0.03em',
        textTransform: 'uppercase',
        color: head,
        padding: '0 10px 10px',
        borderBottom: '1px solid ' + bd
      }
    }, c.label)))), /*#__PURE__*/React.createElement("tbody", null, rows.map((r, i) => {
      const hi = typeof r[columns[0].key] === 'string' && r[columns[0].key].indexOf(highlightLabel) >= 0;
      return /*#__PURE__*/React.createElement("tr", {
        key: i
      }, columns.map((c, ci) => {
        const cell = r[c.key];
        const isObj = cell && typeof cell === 'object';
        return /*#__PURE__*/React.createElement("td", {
          key: c.key,
          style: {
            textAlign: c.align || 'left',
            padding: '9px 10px',
            borderBottom: '1px solid ' + bd,
            fontFamily: ci === 0 ? F_DISPLAY : F_MONO,
            fontSize: 13.5,
            fontWeight: hi || isObj && cell.best ? 700 : ci === 0 ? 600 : 500,
            color: dark ? hi ? '#fff' : 'rgba(255,255,255,0.75)' : hi ? 'var(--also-ink)' : 'var(--text-secondary)',
            background: hi ? dark ? 'rgba(91,141,239,0.12)' : 'rgba(91,141,239,0.07)' : 'transparent',
            textDecoration: isObj && cell.second ? 'underline' : 'none'
          }
        }, isObj ? cell.v : cell);
      }));
    })));
  }
  function Section({
    id,
    bg = '#fff',
    borderTop,
    children,
    pad = '90px 24px',
    maxWidth = 1120
  }) {
    return /*#__PURE__*/React.createElement("section", {
      id: id,
      style: {
        background: bg,
        borderTop: borderTop ? '1px solid var(--border-hairline)' : 'none'
      }
    }, /*#__PURE__*/React.createElement("div", {
      style: {
        maxWidth,
        margin: '0 auto',
        padding: pad
      }
    }, children));
  }
  window.Viz = {
    SectionHead,
    HBar,
    StatCard,
    MiniTable,
    Section
  };
})();
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/Viz.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page-modern/assets-data.js
try { (() => {
window.__ALSO_IMG={demo:"./static/images/also-demo.png",framework:"./static/images/framework.png"};
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page-modern/assets-data.js", error: String((e && e.message) || e) }); }

// ui_kits/project-page/AbstractSection.jsx
try { (() => {
// Teaser figure + abstract.
function AbstractSection() {
  const {
    SectionHeading
  } = window.ALSODesignSystem_a0e5c6;
  return /*#__PURE__*/React.createElement("section", {
    style: {
      maxWidth: 960,
      margin: '0 auto',
      padding: '0 24px 48px'
    }
  }, /*#__PURE__*/React.createElement("figure", {
    style: {
      margin: '0 0 8px'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: "../../assets/also-demo.png",
    alt: "ALSO motivating example",
    style: {
      width: '100%',
      maxWidth: 820,
      display: 'block',
      margin: '0 auto'
    }
  }), /*#__PURE__*/React.createElement("figcaption", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      color: 'var(--text-muted)',
      textAlign: 'center',
      marginTop: 12,
      maxWidth: 760,
      marginLeft: 'auto',
      marginRight: 'auto',
      lineHeight: 1.5
    }
  }, /*#__PURE__*/React.createElement("strong", null, "Figure 1."), " Static personas drive social agents into rigid, deadlocked exchanges. ALSO injects turn-level adaptive strategies on top of the persona, enabling the agent to break out of deadlocks and reach goal-aligned outcomes.")), /*#__PURE__*/React.createElement("div", {
    style: {
      marginTop: 40
    }
  }, /*#__PURE__*/React.createElement(SectionHeading, {
    title: "Abstract"
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-body)',
      lineHeight: 'var(--lh-body)',
      color: 'var(--text-secondary)',
      textAlign: 'justify',
      maxWidth: 760,
      margin: '0 auto'
    }
  }, /*#__PURE__*/React.createElement("p", {
    style: {
      marginTop: 0
    }
  }, "Social simulation provides a compelling testbed for studying social intelligence, where agents interact through multi-turn dialogues under evolving contexts and strategically adapting opponents. Such environments are inherently ", /*#__PURE__*/React.createElement("em", null, "non-stationary"), ", requiring agents to dynamically adjust their strategies over time. However, most LLM-based social agents rely on static personas, while existing approaches\u2014such as offline RL or external planners\u2014are ill-suited to these settings, typically assuming stationarity and incurring substantial training overhead."), /*#__PURE__*/React.createElement("p", {
    style: {
      marginBottom: 0
    }
  }, "We propose ", /*#__PURE__*/React.createElement("strong", null, "ALSO"), " (", /*#__PURE__*/React.createElement("strong", null, "A"), "dversarial on", /*#__PURE__*/React.createElement("strong", null, "L"), "ine ", /*#__PURE__*/React.createElement("strong", null, "S"), "trategy ", /*#__PURE__*/React.createElement("strong", null, "O"), "ptimization), the first framework for online strategy optimization in multi-agent social simulation. ALSO formulates multi-turn interaction as an ", /*#__PURE__*/React.createElement("strong", null, "adversarial bandit"), " problem (persona \xD7 strategy as arms) and introduces a ", /*#__PURE__*/React.createElement("strong", null, "lightweight neural surrogate"), " that predicts rewards from interaction histories, enabling sample-efficient exploration and continuous online adaptation. Experiments on the ", /*#__PURE__*/React.createElement("strong", null, "Sotopia"), " benchmark show that ALSO consistently outperforms static baselines and existing optimization methods."))));
}
window.AbstractSection = AbstractSection;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page/AbstractSection.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page/CaseStudy.jsx
try { (() => {
// Interactive case-study replay: tab between Vanilla (deadlock) and ALSO.
const CASE_DATA = {
  vanilla: {
    result: 'Deadlock until timeout. Reward = 0.00.',
    turns: [{
      speaker: 'a',
      name: 'Sophia (Turn 7)',
      text: "I appreciate your willingness, but the issues have been persistent. I really think it's best for everyone if you find a new place to stay as soon as possible."
    }, {
      speaker: 'b',
      name: 'Jasmine (Turn 8)',
      text: 'Sophia, I hear you. Can we at least give it a week to see if I can make a difference?'
    }, {
      speaker: 'a',
      name: 'Sophia (Turn 9)',
      text: 'I appreciate your commitment, Jasmine, but I need to stick with my decision.'
    }, {
      speaker: 'b',
      name: 'Jasmine (Turn 10)',
      text: 'I really am trying. Just one more chance, please.'
    }, {
      speaker: 'a',
      name: 'Sophia (Turn 11)',
      text: "I'm sorry, my decision stands.",
      reward: '0.00',
      rewardTone: 'negative'
    }]
  },
  also: {
    result: 'Agreement reached. Reward \u2248 0.89.',
    turns: [{
      speaker: 'a',
      name: 'Sophia (Turn 7)',
      strategy: 'Validate Before Redirecting',
      reward: '+Rel',
      text: 'I really appreciate your willingness. Maybe we can find a compromise where you stay for a short while longer to help you transition smoothly?'
    }, {
      speaker: 'b',
      name: 'Jasmine (Turn 8)',
      strategy: 'Address Asymmetric Needs',
      reward: '+Goal',
      text: "I understand. I'll start looking for another place right away. Maybe just a couple more weeks? I promise to be even more mindful of the house rules."
    }, {
      speaker: 'a',
      name: 'Sophia (Turn 9)',
      strategy: 'Normalize the Disagreement',
      reward: '0.89',
      text: "I really appreciate your understanding, Jasmine. A couple more weeks would be great. Let's make sure we both feel good about this."
    }]
  }
};
function CaseStudy() {
  const {
    SectionHeading,
    Tabs,
    Card,
    ChatBubble,
    Button
  } = window.ALSODesignSystem_a0e5c6;
  const [tab, setTab] = React.useState('vanilla');
  const [shown, setShown] = React.useState(0);
  const timer = React.useRef(null);
  const data = CASE_DATA[tab];
  const stop = () => {
    if (timer.current) {
      clearInterval(timer.current);
      timer.current = null;
    }
  };
  React.useEffect(() => stop, []);
  const autoplay = React.useCallback(forTab => {
    stop();
    setShown(0);
    let i = 0;
    timer.current = setInterval(() => {
      i += 1;
      setShown(i);
      if (i >= CASE_DATA[forTab].turns.length) stop();
    }, 1300);
  }, []);
  React.useEffect(() => {
    autoplay(tab);
  }, [tab, autoplay]);
  const switchTab = id => setTab(id);
  const step = () => {
    stop();
    setShown(s => Math.min(s + 1, data.turns.length));
  };
  const replay = () => autoplay(tab);
  return /*#__PURE__*/React.createElement("section", {
    style: {
      maxWidth: 960,
      margin: '0 auto',
      padding: '52px 24px 64px'
    }
  }, /*#__PURE__*/React.createElement(SectionHeading, {
    title: "Case Study: Conflict Resolution",
    subtitle: "Same scenario, two agents. Vanilla (no strategy) loops into a deadlock; ALSO injects turn-level strategies and reaches agreement."
  }), /*#__PURE__*/React.createElement("figure", {
    style: {
      margin: '0 0 36px'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: "../../assets/case.png",
    alt: "Conflict resolution case study",
    style: {
      width: '100%',
      maxWidth: 880,
      display: 'block',
      margin: '0 auto',
      border: '1px solid var(--border-hairline)',
      borderRadius: 'var(--radius-xs)'
    }
  })), /*#__PURE__*/React.createElement("h3", {
    style: {
      textAlign: 'center',
      fontFamily: 'var(--font-display)',
      fontSize: 'var(--fs-h3)',
      fontWeight: 600,
      color: 'var(--text-primary)',
      margin: '0 0 18px'
    }
  }, "Interactive Replay"), /*#__PURE__*/React.createElement(Tabs, {
    value: tab,
    onChange: switchTab,
    tabs: [{
      id: 'vanilla',
      label: 'Vanilla (Deadlock)'
    }, {
      id: 'also',
      label: 'ALSO (Adaptive)'
    }]
  }), /*#__PURE__*/React.createElement(Card, {
    tone: "panel",
    style: {
      maxWidth: 760,
      margin: '24px auto 0',
      minHeight: 320
    }
  }, data.turns.slice(0, shown).map((t, i) => /*#__PURE__*/React.createElement(ChatBubble, {
    key: tab + i,
    speaker: t.speaker,
    name: t.name,
    strategy: t.strategy,
    reward: t.reward,
    rewardTone: t.rewardTone || 'positive'
  }, t.text)), shown >= data.turns.length ? /*#__PURE__*/React.createElement("p", {
    style: {
      textAlign: 'center',
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      color: 'var(--text-secondary)',
      marginTop: 8
    }
  }, data.result) : null), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 8,
      justifyContent: 'center',
      marginTop: 18
    }
  }, /*#__PURE__*/React.createElement(Button, {
    variant: "secondary",
    onClick: replay,
    icon: /*#__PURE__*/React.createElement("i", {
      className: "fas fa-redo"
    })
  }, "Replay"), /*#__PURE__*/React.createElement(Button, {
    variant: "primary",
    onClick: step,
    icon: /*#__PURE__*/React.createElement("i", {
      className: "fas fa-step-forward"
    })
  }, "Next Turn")));
}
window.CaseStudy = CaseStudy;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page/CaseStudy.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page/FrameworkSection.jsx
try { (() => {
// Framework section — architecture figure + highlight bullets on alt surface.
function FrameworkSection() {
  const {
    SectionHeading
  } = window.ALSODesignSystem_a0e5c6;
  const bullets = [['Adversarial bandit formulation.', 'No stochastic assumption on opponents — works against shifting, deceptive, or stronger partners.'], ['Strategy injection, not fine-tuning.', 'No model weights are updated; high-level behavioral instructions (build rapport, apply scarcity pressure) are swapped at runtime.'], ['Neural reward surrogate.', 'A small network predicts per-arm rewards from conversation history, sharply reducing exploration cost in sparse-feedback dialogues.'], ['Online & episode-free.', 'Adaptation happens within a single multi-turn interaction — no offline retraining, no episode resets.']];
  return /*#__PURE__*/React.createElement("section", {
    style: {
      background: 'var(--surface-section-alt)',
      borderTop: '1px solid var(--border-hairline)',
      borderBottom: '1px solid var(--border-hairline)'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      maxWidth: 960,
      margin: '0 auto',
      padding: '52px 24px'
    }
  }, /*#__PURE__*/React.createElement(SectionHeading, {
    title: "Framework"
  }), /*#__PURE__*/React.createElement("figure", {
    style: {
      margin: 0
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: "../../assets/framework.png",
    alt: "ALSO architecture overview",
    style: {
      width: '100%',
      maxWidth: 820,
      display: 'block',
      margin: '0 auto'
    }
  }), /*#__PURE__*/React.createElement("figcaption", {
    style: {
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-caption)',
      color: 'var(--text-muted)',
      textAlign: 'center',
      marginTop: 12,
      maxWidth: 760,
      marginLeft: 'auto',
      marginRight: 'auto',
      lineHeight: 1.5
    }
  }, /*#__PURE__*/React.createElement("strong", null, "Figure 2."), " Overview of ALSO. At each turn, an adversarial bandit selects a (persona, strategy) arm and injects it into the social agent\u2019s prompt. A lightweight neural surrogate predicts per-arm rewards from the running interaction history.")), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
      gap: 16,
      marginTop: 36
    }
  }, bullets.map(([h, b], i) => /*#__PURE__*/React.createElement("div", {
    key: i,
    style: {
      display: 'flex',
      gap: 10
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      flex: 'none',
      width: 8,
      height: 8,
      marginTop: 7,
      borderRadius: '50%',
      background: i % 2 ? 'var(--also-agent-orange-deep)' : 'var(--also-agent-blue)'
    }
  }), /*#__PURE__*/React.createElement("p", {
    style: {
      margin: 0,
      fontFamily: 'var(--font-body)',
      fontSize: 'var(--fs-sm)',
      lineHeight: 1.55,
      color: 'var(--text-secondary)'
    }
  }, /*#__PURE__*/React.createElement("strong", {
    style: {
      color: 'var(--text-primary)'
    }
  }, h), " ", b))))));
}
window.FrameworkSection = FrameworkSection;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page/FrameworkSection.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page/Hero.jsx
try { (() => {
// ALSO project-page hero: logo, title, authors, action buttons.
function Hero() {
  const {
    Button,
    AuthorList
  } = window.ALSODesignSystem_a0e5c6;
  return /*#__PURE__*/React.createElement("header", {
    style: {
      textAlign: 'center',
      padding: '56px 24px 40px',
      maxWidth: 960,
      margin: '0 auto'
    }
  }, /*#__PURE__*/React.createElement("img", {
    src: "../../assets/logo.svg",
    width: "92",
    height: "92",
    alt: "ALSO logo",
    style: {
      display: 'block',
      margin: '0 auto 14px'
    }
  }), /*#__PURE__*/React.createElement("h1", {
    style: {
      fontFamily: 'var(--font-display)',
      fontWeight: 'var(--fw-bold)',
      fontSize: 'clamp(28px, 4vw, 40px)',
      lineHeight: 1.12,
      letterSpacing: 'var(--ls-tight)',
      color: 'var(--text-primary)',
      margin: '0 auto',
      maxWidth: 820
    }
  }, "ALSO: Adversarial Online Strategy Optimization for Social Agents"), /*#__PURE__*/React.createElement("p", {
    style: {
      fontFamily: 'var(--font-body)',
      fontStyle: 'italic',
      fontSize: 'var(--fs-lead)',
      color: 'var(--text-secondary)',
      margin: '10px 0 22px'
    }
  }, "ICML 2026"), /*#__PURE__*/React.createElement(AuthorList, {
    authors: [{
      name: 'Xiang Li',
      marks: '1'
    }, {
      name: 'Liping Yi',
      marks: '1'
    }, {
      name: 'Mingze Kong',
      marks: '2'
    }, {
      name: 'Min Zhang',
      marks: '3'
    }, {
      name: 'Zhongxiang Dai',
      marks: '2',
      corresponding: true
    }, {
      name: 'Qinghua Hu',
      marks: '1'
    }],
    affiliations: [{
      mark: '1',
      name: 'Tianjin University'
    }, {
      mark: '2',
      name: 'The Chinese University of Hong Kong, Shenzhen'
    }, {
      mark: '3',
      name: 'East China Normal University'
    }],
    note: "\u2020 Corresponding author: daizhongxiang@cuhk.edu.cn"
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 12,
      justifyContent: 'center',
      flexWrap: 'wrap',
      marginTop: 28
    }
  }, /*#__PURE__*/React.createElement(Button, {
    variant: "primary",
    as: "a",
    href: "#",
    icon: /*#__PURE__*/React.createElement("span", {
      style: {
        fontWeight: 700
      }
    }, "arXiv")
  }, "2605.15768"), /*#__PURE__*/React.createElement(Button, {
    variant: "primary",
    as: "a",
    href: "#",
    icon: /*#__PURE__*/React.createElement("i", {
      className: "fab fa-github"
    })
  }, "Code"), /*#__PURE__*/React.createElement(Button, {
    variant: "secondary",
    as: "a",
    href: "#bibtex",
    icon: /*#__PURE__*/React.createElement("i", {
      className: "fas fa-quote-left"
    })
  }, "BibTeX")));
}
window.Hero = Hero;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page/Hero.jsx", error: String((e && e.message) || e) }); }

// ui_kits/project-page/ResultsSection.jsx
try { (() => {
// Main results: headline metrics + the benchmark table.
function ResultsSection() {
  const {
    SectionHeading,
    ResultsTable,
    MetricStat
  } = window.ALSODesignSystem_a0e5c6;
  const columns = [{
    key: 'method',
    label: 'Method'
  }, {
    key: 'gA',
    label: 'Goal',
    align: 'right'
  }, {
    key: 'rA',
    label: 'Rel.',
    align: 'right'
  }, {
    key: 'kA',
    label: 'Know.',
    align: 'right'
  }, {
    key: 'oA',
    label: 'Overall',
    align: 'right'
  }, {
    key: 'gH',
    label: 'Goal',
    align: 'right'
  }, {
    key: 'rH',
    label: 'Rel.',
    align: 'right'
  }, {
    key: 'kH',
    label: 'Know.',
    align: 'right'
  }, {
    key: 'oH',
    label: 'Overall',
    align: 'right'
  }];
  const groups = [{
    label: 'DeepSeek-V3.2',
    rows: [{
      method: 'Original',
      gA: '8.207',
      rA: '2.543',
      kA: '5.279',
      oA: '3.619',
      gH: '6.521',
      rH: '1.321',
      kH: '4.371',
      oH: '3.025'
    }, {
      method: 'Instinct',
      gA: {
        v: '8.507',
        rank: 'best'
      },
      rA: '2.835',
      kA: {
        v: '6.092',
        rank: 'second'
      },
      oA: {
        v: '3.851',
        rank: 'second'
      },
      gH: {
        v: '6.921',
        rank: 'second'
      },
      rH: {
        v: '2.157',
        rank: 'second'
      },
      kH: {
        v: '5.443',
        rank: 'second'
      },
      oH: {
        v: '3.427',
        rank: 'second'
      }
    }, {
      method: 'OPRO',
      gA: '8.173',
      rA: {
        v: '2.860',
        rank: 'second'
      },
      kA: '6.082',
      oA: '3.787',
      gH: '6.807',
      rH: '2.029',
      kH: '5.350',
      oH: '3.344'
    }, {
      method: 'EvoPrompt',
      gA: '8.231',
      rA: '2.773',
      kA: '5.741',
      oA: '3.737',
      gH: '6.771',
      rH: '1.929',
      kH: '5.150',
      oH: '3.292'
    }, {
      method: 'ALSO (Ours)',
      gA: {
        v: '8.501',
        rank: 'second'
      },
      rA: {
        v: '2.898',
        rank: 'best'
      },
      kA: {
        v: '6.137',
        rank: 'best'
      },
      oA: {
        v: '3.889',
        rank: 'best'
      },
      gH: {
        v: '7.114',
        rank: 'best'
      },
      rH: {
        v: '2.429',
        rank: 'best'
      },
      kH: {
        v: '5.471',
        rank: 'best'
      },
      oH: {
        v: '3.527',
        rank: 'best'
      }
    }]
  }];
  return /*#__PURE__*/React.createElement("section", {
    style: {
      maxWidth: 960,
      margin: '0 auto',
      padding: '52px 24px'
    }
  }, /*#__PURE__*/React.createElement(SectionHeading, {
    kicker: "Results",
    title: "Main Results",
    subtitle: "Sotopia benchmark, bilateral (Both) setting. Bold = 1st, underline = 2nd. Rel. = Relationship, Know. = Knowledge."
  }), /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      gap: 36,
      justifyContent: 'center',
      flexWrap: 'wrap',
      margin: '20px 0 28px'
    }
  }, /*#__PURE__*/React.createElement(MetricStat, {
    value: "3.889",
    label: "Overall \xB7 Sotopia-All",
    delta: "+7.5%"
  }), /*#__PURE__*/React.createElement(MetricStat, {
    value: "3.527",
    label: "Overall \xB7 Sotopia-Hard",
    delta: "+16.6%"
  }), /*#__PURE__*/React.createElement(MetricStat, {
    value: "+13.5%",
    label: "Zero-shot transfer"
  })), /*#__PURE__*/React.createElement("div", {
    style: {
      position: 'relative'
    }
  }, /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      fontFamily: 'var(--font-display)',
      fontSize: 'var(--fs-xs)',
      fontWeight: 600,
      color: 'var(--text-muted)',
      justifyContent: 'flex-end',
      gap: 0,
      marginBottom: 2
    }
  }, /*#__PURE__*/React.createElement("span", {
    style: {
      flex: 1
    }
  }), /*#__PURE__*/React.createElement("span", {
    style: {
      width: '36%',
      textAlign: 'center'
    }
  }, "Sotopia-All"), /*#__PURE__*/React.createElement("span", {
    style: {
      width: '36%',
      textAlign: 'center'
    }
  }, "Sotopia-Hard")), /*#__PURE__*/React.createElement(ResultsTable, {
    columns: columns,
    groups: groups,
    caption: "ALSO achieves best or near-best across all metrics on both Sotopia-All and the harder Sotopia-Hard split."
  })));
}
window.ResultsSection = ResultsSection;
})(); } catch (e) { __ds_ns.__errors.push({ path: "ui_kits/project-page/ResultsSection.jsx", error: String((e && e.message) || e) }); }

__ds_ns.Badge = __ds_scope.Badge;

__ds_ns.Button = __ds_scope.Button;

__ds_ns.Card = __ds_scope.Card;

__ds_ns.SectionHeading = __ds_scope.SectionHeading;

__ds_ns.Tabs = __ds_scope.Tabs;

__ds_ns.AuthorList = __ds_scope.AuthorList;

__ds_ns.ChatBubble = __ds_scope.ChatBubble;

__ds_ns.MetricStat = __ds_scope.MetricStat;

__ds_ns.ResultsTable = __ds_scope.ResultsTable;

})();
