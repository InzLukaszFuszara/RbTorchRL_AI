import { Accordion, Button, Card } from 'react-bootstrap';
import { Link, Navigate, useParams } from 'react-router-dom';
import Step, { Code, Output, Text } from './Step.jsx';
import { program, tutorials } from './content.js';
import { useLanguage } from './i18n.jsx';
import { useCompleted } from './progress.js';

function Exercise({ exercise }) {
  const { lang, t } = useLanguage();
  return (
    <section className="exercise mb-5">
      <h2 className="h5">{t.exercise}</h2>
      <Text>{exercise.text[lang]}</Text>
      <Accordion>
        <Accordion.Item eventKey="solution">
          <Accordion.Header>{t.solution}</Accordion.Header>
          <Accordion.Body>
            <p>{t.solutionHint}</p>
            <Card className="overflow-hidden">
              <Code code={exercise.code} />
              <Output text={exercise.output} />
            </Card>
          </Accordion.Body>
        </Accordion.Item>
      </Accordion>
    </section>
  );
}

function Neighbour({ tutorial, label, className }) {
  const { lang } = useLanguage();
  if (!tutorial) return <span />;
  return (
    <Link to={`/${lang}/tutorial/${tutorial.id}`} className={className}>
      <span className="small text-body-secondary d-block">{label}</span>
      {tutorial.title[lang]}
    </Link>
  );
}

function Content({ tutorial }) {
  const { lang, t } = useLanguage();
  const [done, toggle] = useCompleted(tutorial.id);
  const { number } = tutorial;
  return (
    <article className="reading">
      <title>{`${tutorial.title[lang]} · ${t.title}`}</title>
      <p className="text-body-secondary mb-1">
        {number} / {tutorials.length} · {t[tutorial.level]}
      </p>
      <h1 className="fw-bold">{tutorial.title[lang]}</h1>
      <p className="lead">{tutorial.summary[lang]}</p>
      <p>{t.howTo(tutorial.file)}</p>
      {tutorial.seconds && <p>{t.duration(tutorial.seconds)}</p>}
      <p className="mb-5">
        <a
          className="btn btn-sm btn-outline-secondary"
          download={tutorial.file}
          href={`data:text/x-ruby;charset=utf-8,${encodeURIComponent(program(tutorial))}`}
        >
          {t.download}
        </a>
      </p>
      {tutorial.steps.map((step, index) => (
        <Step key={step.title.en} step={step} number={index + 1} />
      ))}
      <Exercise exercise={tutorial.exercise} />
      <Button variant={done ? 'outline-success' : 'success'} onClick={toggle} aria-pressed={done}>
        {done ? t.markUndone : t.markDone}
      </Button>
      <nav className="d-flex justify-content-between gap-4 mt-4 pt-4 border-top">
        <Neighbour tutorial={tutorials[number - 2]} label={t.previous} />
        <Neighbour tutorial={tutorials[number]} label={t.next} className="text-end" />
      </nav>
    </article>
  );
}

export default function Tutorial() {
  const { id } = useParams();
  const { lang } = useLanguage();
  const tutorial = tutorials.find((item) => item.id === id);
  if (!tutorial) return <Navigate to={`/${lang}`} replace />;
  return <Content key={id} tutorial={tutorial} />;
}
