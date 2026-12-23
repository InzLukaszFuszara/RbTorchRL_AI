import { Badge, Col, ListGroup, Row } from 'react-bootstrap';
import { Link } from 'react-router-dom';
import { LEVELS, byLevel } from './content.js';
import { useLanguage } from './i18n.jsx';
import { completed } from './progress.js';

function Level({ level, done }) {
  const { lang, t } = useLanguage();
  const items = byLevel(level);
  const count = items.filter(({ id }) => done.includes(id)).length;
  return (
    <section className="mb-5" aria-labelledby={level}>
      <Row>
        <Col lg={4} className="mb-3">
          <h2 id={level} className="h4 mb-1">
            {t[level]}
          </h2>
          <p className="text-body-secondary mb-1">{t[`${level}Lead`]}</p>
          <p className="small text-body-secondary">
            {count} / {items.length} {t.done}
          </p>
        </Col>
        <Col lg={8}>
          <ListGroup>
            {items.map((tutorial) => (
              <ListGroup.Item
                key={tutorial.id}
                as={Link}
                action
                to={`/${lang}/tutorial/${tutorial.id}`}
                className="d-flex gap-3 py-3"
              >
                <span className="tutorial-number text-ruby fw-bold">{tutorial.number}</span>
                <span className="flex-grow-1">
                  <span className="tutorial-title fw-semibold d-block">{tutorial.title[lang]}</span>
                  <span className="small text-body-secondary">{tutorial.summary[lang]}</span>
                </span>
                {done.includes(tutorial.id) && (
                  <Badge bg="success" className="align-self-center" aria-label={t.done}>
                    ✓
                  </Badge>
                )}
              </ListGroup.Item>
            ))}
          </ListGroup>
        </Col>
      </Row>
    </section>
  );
}

export default function Home() {
  const { lang, t } = useLanguage();
  const done = completed();
  return (
    <>
      <title>{t.title}</title>
      <header className="mb-5">
        <h1 className="display-5 fw-bold">{t.title}</h1>
        <p className="lead">{t.lead}</p>
        <Link to={`/${lang}/install`} className="btn btn-ruby">
          {t.start}
        </Link>
      </header>
      {LEVELS.map((level) => (
        <Level key={level} level={level} done={done} />
      ))}
    </>
  );
}
