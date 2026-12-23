# language: pl
Funkcja: Tutoriale eksperckie
  Czytelnik kopiuje kod ze strony, uruchamia go i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                            | wynik |
      | Uczenie z gotowych nagrań           | true  |
      | Zespół agentów                      | true  |
      | Model świata i planowanie           | true  |
      | Dreamer: nauka we śnie              | true  |
      | Przeszukiwanie drzewa i samouczenie | 2     |
