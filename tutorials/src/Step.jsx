import hljs from 'highlight.js/lib/core';
import bash from 'highlight.js/lib/languages/bash';
import ruby from 'highlight.js/lib/languages/ruby';
import { useState } from 'react';
import { Button, Card } from 'react-bootstrap';
import Markdown from 'react-markdown';
import { useLanguage } from './i18n.jsx';

hljs.registerLanguage('ruby', ruby);
hljs.registerLanguage('bash', bash);

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Schowek przeglądarki może być zablokowany dla pliku otwartego z dysku.
    const area = document.createElement('textarea');
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand('copy');
    area.remove();
  }
}

export function Code({ code, language = 'ruby' }) {
  const { t } = useLanguage();
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await copyText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <div className="code position-relative">
      <Button size="sm" variant="outline-secondary" className="copy" onClick={copy}>
        {copied ? t.copied : t.copy}
      </Button>
      <pre className="mb-0 p-3">
        <code dangerouslySetInnerHTML={{ __html: hljs.highlight(code.trimEnd(), { language }).value }} />
      </pre>
    </div>
  );
}

export function Output({ text }) {
  const { t } = useLanguage();
  if (!text) return null;
  return (
    <div className="border-top">
      <div className="small text-body-secondary px-3 pt-2">{t.output}</div>
      <pre className="output mb-0 px-3 pb-3 pt-1">{text.trimEnd()}</pre>
      {text.includes('≈') && <div className="small text-body-secondary px-3 pb-2">{t.approximate}</div>}
    </div>
  );
}

export const Text = ({ children }) => (
  <div className="text">
    <Markdown>{children}</Markdown>
  </div>
);

export default function Step({ step, number, language }) {
  const { lang, t } = useLanguage();
  return (
    <section className="step mb-5">
      <h2 className="h5">
        <span className="text-ruby">
          {t.step} {number}.
        </span>{' '}
        {step.title[lang]}
      </h2>
      <Text>{step.text[lang]}</Text>
      <Card className="overflow-hidden">
        <Code code={step.code} language={language} />
        <Output text={step.output} />
      </Card>
    </section>
  );
}
