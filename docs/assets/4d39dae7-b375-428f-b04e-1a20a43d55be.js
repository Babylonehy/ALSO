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