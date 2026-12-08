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