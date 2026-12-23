// Czy wynik programu jest taki jak na stronie? Liczba po znaku ≈ zależy od procesora, więc może być inna.
const mask = (text) => text.trimEnd().replace(/≈ -?\d+(\.\d+)?/g, '≈');

export const sameOutput = (actual, expected) => mask(actual) === mask(expected);
