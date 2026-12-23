import { createContext, useContext } from 'react';

const messages = {
  pl: {
    title: 'Tutoriale RbTorchRL_AI',
    lead: 'Naucz się uczenia ze wzmocnieniem w Ruby: od pierwszej gry po agentów, którzy planują i uczą się w wyobraźni.',
    install: 'Instalacja',
    start: 'Zacznij od instalacji',
    list: 'Lista tutoriali',
    basic: 'Podstawowy',
    intermediate: 'Średnio zaawansowany',
    expert: 'Ekspercki',
    basicLead: 'Środowiska, dane, sieci i pierwsza polityka, która wygrywa.',
    intermediateLead: 'PPO, DQN i SAC od środka, własne gry i straty, obrazy, pamięć.',
    expertLead: 'Uczenie z gotowych danych, zespoły agentów, modele świata, przeszukiwanie drzewa.',
    done: 'ukończone',
    markDone: 'Oznacz jako ukończony',
    markUndone: 'Oznacz jako nieukończony',
    howTo: (file) => (
      <>
        Utwórz pusty plik <code>{file}</code>. Kod każdego kroku dopisz na jego końcu i uruchom całość poleceniem{' '}
        <code>ruby {file}</code>. Pod kodem widzisz, co wypisze ten krok.
      </>
    ),
    duration: (seconds) => `Uczenie w tym tutorialu trwa około ${seconds} s na zwykłym procesorze.`,
    copy: 'Kopiuj',
    copied: 'Skopiowano',
    download: 'Pobierz cały plik',
    output: 'Wynik',
    approximate: 'Liczba po znaku ≈ może być u Ciebie trochę inna.',
    exercise: 'Ćwiczenie',
    solution: 'Pokaż rozwiązanie',
    solutionHint: 'Dopisz rozwiązanie na końcu pliku.',
    previous: 'Poprzedni',
    next: 'Następny',
    step: 'Krok',
    theme: 'Zmień motyw',
    missing: 'Nie ma takiej strony.',
    source: 'Kod źródłowy',
    license: 'Kod przykładów: GPL-3.0-only. Teksty: CC BY-SA 4.0.',
  },
  en: {
    title: 'RbTorchRL_AI tutorials',
    lead: 'Learn reinforcement learning in Ruby: from your first game to agents that plan and train in their imagination.',
    install: 'Installation',
    start: 'Start with installation',
    list: 'Tutorial list',
    basic: 'Basic',
    intermediate: 'Intermediate',
    expert: 'Expert',
    basicLead: 'Environments, data, networks and the first policy that wins.',
    intermediateLead: 'PPO, DQN and SAC from the inside, your own games and losses, images, memory.',
    expertLead: 'Learning from recorded data, teams of agents, world models, tree search.',
    done: 'completed',
    markDone: 'Mark as completed',
    markUndone: 'Mark as not completed',
    howTo: (file) => (
      <>
        Create an empty file named <code>{file}</code>. Add the code of each step at the end of it and run the whole
        file with <code>ruby {file}</code>. Below the code you can see what that step prints.
      </>
    ),
    duration: (seconds) => `Training in this tutorial takes about ${seconds} s on an ordinary CPU.`,
    copy: 'Copy',
    copied: 'Copied',
    download: 'Download the whole file',
    output: 'Output',
    approximate: 'The number after ≈ may be slightly different on your computer.',
    exercise: 'Exercise',
    solution: 'Show the solution',
    solutionHint: 'Add the solution at the end of the file.',
    previous: 'Previous',
    next: 'Next',
    step: 'Step',
    theme: 'Change theme',
    missing: 'There is no such page.',
    source: 'Source code',
    license: 'Example code: GPL-3.0-only. Texts: CC BY-SA 4.0.',
  },
};

export const LANGUAGES = Object.keys(messages);

const Language = createContext('pl');
export const LanguageProvider = Language.Provider;

export function useLanguage() {
  const lang = useContext(Language);
  return { lang, t: messages[lang] };
}
