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