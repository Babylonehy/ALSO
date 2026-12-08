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