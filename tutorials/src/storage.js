// localStorage bywa niedostępny (tryb prywatny, plik z dysku): strona działa wtedy bez zapamiętywania.
export function load(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
}

export function store(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Brak zapisu nie przeszkadza w korzystaniu ze strony.
  }
}
