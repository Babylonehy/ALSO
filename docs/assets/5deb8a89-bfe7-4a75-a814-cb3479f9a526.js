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