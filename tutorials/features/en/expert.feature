Feature: Expert tutorials
  The reader copies code from the site, runs it and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                     | result |
      | Learning from recordings     | true   |
      | A team of agents             | true   |
      | A world model and planning   | true   |
      | Dreamer: learning in a dream | true   |
      | Tree search and self-play    | 2      |
