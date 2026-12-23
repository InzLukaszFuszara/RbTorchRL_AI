import { useState } from 'react';
import { load, store } from './storage.js';

export const completed = () => load('completed', []);

export function useCompleted(id) {
  const [done, setDone] = useState(() => completed().includes(id));
  const toggle = () => {
    const others = completed().filter((item) => item !== id);
    store('completed', done ? others : [...others, id]);
    setDone(!done);
  };
  return [done, toggle];
}
