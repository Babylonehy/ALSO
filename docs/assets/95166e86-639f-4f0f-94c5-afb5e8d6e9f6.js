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
      maxWidth: 1000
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