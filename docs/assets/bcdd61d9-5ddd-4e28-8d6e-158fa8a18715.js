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