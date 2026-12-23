import { useEffect, useState } from 'react';
import { Button, Container, Nav, Navbar } from 'react-bootstrap';
import { Link, Navigate, Route, Routes, useLocation, useParams } from 'react-router-dom';
import Home from './Home.jsx';
import Install from './Install.jsx';
import Tutorial from './Tutorial.jsx';
import { LANGUAGES, LanguageProvider, useLanguage } from './i18n.jsx';
import { load, store } from './storage.js';

const preferredLanguage = () =>
  load('language', null) ?? (navigator.language.toLowerCase().startsWith('pl') ? 'pl' : 'en');

function useTheme() {
  const [theme, setTheme] = useState(() =>
    load('theme', window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
  );
  useEffect(() => {
    document.documentElement.dataset.bsTheme = theme;
  }, [theme]);
  const toggle = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    store('theme', next);
  };
  return [theme, toggle];
}

function Header() {
  const { lang, t } = useLanguage();
  const [theme, toggleTheme] = useTheme();
  const { pathname } = useLocation();
  const translated = (code) => pathname.replace(/^\/\w+/, `/${code}`);
  return (
    <Navbar className="border-bottom bg-body" sticky="top">
      <Container>
        <Navbar.Brand as={Link} to={`/${lang}`} className="fw-bold">
          RbTorch<span className="text-ruby">RL_AI</span>
        </Navbar.Brand>
        <Nav className="me-auto">
          <Nav.Link as={Link} to={`/${lang}/install`}>
            {t.install}
          </Nav.Link>
        </Nav>
        <Nav className="align-items-center">
          {LANGUAGES.map((code) => (
            <Nav.Link
              key={code}
              as={Link}
              to={translated(code)}
              active={code === lang}
              aria-current={code === lang}
              hrefLang={code}
              lang={code}
              title={code === 'pl' ? 'Polski' : 'English'}
            >
              {code.toUpperCase()}
            </Nav.Link>
          ))}
          <Button variant="link" className="nav-link px-2" onClick={toggleTheme} aria-label={t.theme} title={t.theme}>
            {theme === 'dark' ? '☀' : '☾'}
          </Button>
        </Nav>
      </Container>
    </Navbar>
  );
}

function Missing() {
  const { lang, t } = useLanguage();
  return (
    <>
      <p>{t.missing}</p>
      <Link to={`/${lang}`}>{t.list}</Link>
    </>
  );
}

function Page() {
  const { lang } = useParams();
  const { pathname } = useLocation();
  const known = LANGUAGES.includes(lang);
  useEffect(() => {
    if (!known) return;
    document.documentElement.lang = lang;
    store('language', lang);
  }, [known, lang]);
  useEffect(() => {
    window.scrollTo(0, 0); // w nowych przeglądarkach zwraca Promise, więc bez skróconego zapisu funkcji
  }, [pathname]);
  if (!known) return <Navigate to={`/${preferredLanguage()}`} replace />;
  return (
    <LanguageProvider value={lang}>
      <Header />
      <Container as="main" className="py-4 py-lg-5">
        <Routes>
          <Route index element={<Home />} />
          <Route path="install" element={<Install />} />
          <Route path="tutorial/:id" element={<Tutorial />} />
          <Route path="*" element={<Missing />} />
        </Routes>
      </Container>
      <Footer />
    </LanguageProvider>
  );
}

function Footer() {
  const { t } = useLanguage();
  return (
    <footer className="border-top py-4 small text-body-secondary">
      <Container className="d-flex flex-wrap justify-content-between gap-2">
        <span>{t.license}</span>
        <a href="https://github.com/InzLukaszFuszara/RbTorchRL_AI" className="link-secondary">
          {t.source}
        </a>
      </Container>
    </footer>
  );
}

export default function App() {
  return (
    <Routes>
      <Route path="/:lang/*" element={<Page />} />
      <Route path="*" element={<Navigate to={`/${preferredLanguage()}`} replace />} />
    </Routes>
  );
}
