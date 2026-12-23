# language: pl
Funkcja: Tutoriale podstawowe
  Czytelnik kopiuje kod ze strony, uruchamia go i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                     | wynik                    |
      | Pierwsza gra                 | 9                        |
      | Tensory w pigułce            | 1 0 1 [ CPULongType{3} ] |
      | Jak uczy się sieć            | true                     |
      | TensorDict: słownik tensorów | 6.0                      |
      | Działania na całym słowniku  | :float64                 |
      | Co wolno w tej grze          | 10.0                     |
      | Zapis przebiegu gry          | true                     |
      | Wiele gier naraz             | 12800 [64, 200, 1]       |
      | Licznik kroków i suma nagród | 4.0                      |
      | Dane wygodne dla sieci       | 1.0                      |
      | Sieć                         | [10, 1]                  |
      | Polityka bez uczenia         | true                     |
      | Polityka                     | 2 0.2                    |
      | Akcje ciągłe                 | 5.0                      |
      | Wartości akcji               | [1000, 20, 2]            |
      | Pamięć doświadczeń           | 30 2                     |
      | Kolektor danych              | 9                        |
      | Który ruch był dobry         | 100                      |
      | Pierwsza nauczona polityka   | true                     |
      | Gotowy trener i zapis sieci  | true                     |
