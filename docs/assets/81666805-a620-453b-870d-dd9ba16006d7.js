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