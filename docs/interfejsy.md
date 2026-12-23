# Wspólne interfejsy

Metody o tych nazwach działają wszędzie tak samo, więc klasy opisują je osobno tylko wtedy, gdy robią coś więcej.
Zgodność opisów z kodem sprawdza `test/documentation_test.rb`.

## Moduły na TensorDict i sieci

| Metoda | Działanie |
| --- | --- |
| `call`, `forward` | moduł na `TensorDict` zapisuje wyniki w podanym słowniku i go zwraca; sieć przyjmuje i zwraca tensory; strata zwraca nowy słownik z wpisami `loss_*` |
| `in_keys`, `out_keys` | wpisy odczytywane i zapisywane |
| `parameters` | uczone wagi |
| `deep_copy` | niezależna kopia o tych samych wagach |

## Stan

| Metoda | Działanie |
| --- | --- |
| `state_dict` | stan potrzebny do wznowienia pracy jako `TensorDict` |
| `load_state_dict` | wczytuje wynik `state_dict` obiektu zbudowanego tak samo i zwraca `self` |
| `step` | jeden krok: środowiska, optymalizatora, harmonogramu albo aktualizacji sieci docelowej |
| `reset` | zaczyna od nowa: epizod, sekwencję albo licznik |
| `attach_to` | dołącza składnik do trenera; wywołuje ją `Trainer#attach` |

## Rozkłady

| Metoda | Działanie |
| --- | --- |
| `sample`, `rsample` | próbka o kształcie `[*shape, *wsad]`; `rsample` przepuszcza gradient do parametrów |
| `rsample?` | czy rozkład ma `rsample` |
| `log_prob` | logarytm prawdopodobieństwa albo gęstości |
| `mean`, `mode`, `deterministic_sample` | średnia, najbardziej prawdopodobna wartość i akcja w trybie `:deterministic` |
| `entropy` | entropia, o ile ma wzór |

## Transformacje środowisk

| Metoda | Działanie |
| --- | --- |
| `transform_observation_spec`, `transform_action_spec`, `transform_reward_spec` | specyfikacja po transformacji |
| `inverse` | przekształca słownik polityki przed przekazaniem do środowiska |

## Kolekcje i wydruk

| Metoda | Działanie |
| --- | --- |
| `size`, `length`, `empty?`, `clear` | liczba elementów, czy ich brak i usunięcie wszystkich |
| `inspect`, `to_s` | krótki opis |
