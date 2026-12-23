import Step, { Text } from './Step.jsx';
import { installIntro, installSteps, tutorials } from './content.js';
import { useLanguage } from './i18n.jsx';
import { Link } from 'react-router-dom';

export default function Install() {
  const { lang, t } = useLanguage();
  const [first] = tutorials;
  return (
    <article className="reading">
      <title>{`${t.install} · ${t.title}`}</title>
      <h1 className="fw-bold mb-3">{t.install}</h1>
      <Text>{installIntro[lang]}</Text>
      {installSteps.map((step, index) => (
        <Step key={step.title.en} step={step} number={index + 1} language="bash" />
      ))}
      <Link to={`/${lang}/tutorial/${first.id}`} className="btn btn-ruby">
        {t.next}: {first.title[lang]}
      </Link>
    </article>
  );
}
