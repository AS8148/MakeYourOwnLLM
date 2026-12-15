import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_quantity_proofs import compare_quantity_return
from scripts.data_audit.tinygsm_recipe_closure import recipe_closure_claim as recipe
from scripts.data_audit.tinygsm_relation_closure import legacy_joint_reading_claim
from scripts.data_audit.tinygsm_relation_closure import (
    relation_closure_claim as relation,
)
from scripts.data_audit.tinygsm_relative_residual import (
    relative_residual_claim as v6_relative,
)
from scripts.data_audit.tinygsm_roster_closure import roster_closure_claim as roster
from scripts.data_audit.tinygsm_stock_closure import stock_closure_claim as stock


class ClosureTests(unittest.TestCase):
    def expect(self, fn, cases):
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                claim = fn(prompt)
                self.assertEqual(claim.expected if claim else None, expected)

    def test_rosters_do_not_infer_binary_gender(self):
        self.expect(roster, [
            ('A school has 350 students. If 20% of the students are absent, how many students are present?', F(280)),
            ('A school has 350 students, and 20% of the students are absent. How many students are present?', F(280)),
            ('In a class of 30 students, 60% are girls and the rest are boys. How many boys are in the class?', F(12)),
            ('A company has 100 employees. If 30% of the employees are male and the rest are female, how many female employees are there?', F(70)),
            ('In a class, 20% of the students are girls and the rest are boys. If there are 40 boys in the class, how many students are there in total?', F(50)),
            ('A classroom has 40 students and all are boys or girls. The ratio of girls to boys is 3:2. How many boys are there?', F(16)),
            ('A classroom has 40 students. The ratio of girls to boys is 3:2. How many boys are there?', None),
            ('A class has 30 students. If 40% of the students are girls, how many boys are there?', None),
            ('A class has 30 students. If 40% of the students are girls, how many of the teachers are girls?', None),
            ('A class has 30 students. If 40% of them are absent, how many students are present tomorrow?', None),
            ('A class has 30 students. If 40% of them are absent, how many students are present in a class?', None),
            ('A class has 46 students. If 20% of them are absent, how many students are present?', None),
            ('The ratio of boys to girls in a class is 3:2. If there are 18 boys in a class, how many girls are there?', None),
            ('A class has 30 students. Eight of them are boys. What percentage of the class are boys?', F(80, 3)),
            ('In a class of 50 students, 70% of them are boys. If there are 25 girls, how many boys are there in the class?', None),
            ('A school has 20 students. Half of them are girls today. How many girls were enrolled in the school?', None),
            ('A school has 20 students. Half of them are girls today. How many girls are enrolled in the school?', F(10)),
            ('A school has 20 students. Half of them are girls today. How many of them were girls?', None),
            ('A school has 20 students. Half of them are girls today. How many students were there in all?', None),
            ('A school has 20 students. 60% of them are girls and the rest are boys. How many more girls than boys were there?', None),
            ('A school has 20 students. Ten of them are girls. What percentage of the school were girls?', None),
            ('A school had 20 students. Half of them were girls. How many girls were enrolled in the school?', F(10)),
        ])

    def test_category_partition_and_anchors(self):
        self.expect(roster, [
            ('In a basket, there are a total of 63 apples and oranges. The ratio of apples to oranges is 3:4. How many oranges are in the basket?', F(36)),
            ('In a fruit basket, the ratio of apples to oranges is 3:2. If there are 21 apples, how many oranges are there?', F(14)),
            ('In a basket, there are 5 apples for every 3 oranges. If there are 12 oranges, how many apples are in the basket?', F(20)),
            ('The ratio of red marbles to blue marbles in a jar is 3:2. If there are 12 blue marbles, how many red marbles are there?', F(18)),
            ('The ratio of red coins to blue coins in a jar is 3:2. If there are 12 blue marbles, how many red marbles are there?', None),
            ('A jar contains 30 marbles divided into red and blue. The ratio of red marbles to blue marbles is 2:3. How many blue marbles are there?', F(18)),
            ('A jar contains 30 marbles all of which are red or blue. The ratio of red marbles to blue marbles is 2:3. How many blue marbles are there?', None),
            ('A jar contains 30 marbles divided into red and blue. The ratio of red marbles to blue marbles is 2:3. How many blue coins are there?', None),
            ('A jar contains 30 marbles divided into red and blue. The ratio of red marbles to blue marbles is 2:3. How many blue marbles are in the box?', None),
            ('A jar contains 30 marbles divided into red and blue. The ratio of red marbles to blue marbles in a jar is 2:3. How many blue marbles are there?', None),
        ])

    def test_team_records_close_games_not_scheduled_fixtures(self):
        self.expect(roster, [
            ('A basketball team won 75% of their games. If they played 20 games, how many games did they win?', F(15)),
            ('A football team played 16 games last season and won 75% of them. How many games did the team win?', F(12)),
            ('A football team played 16 games last season and won 75% of them. How many games did the team not win?', F(4)),
            ('A football team played 16 games last season and won 75% of them. How many games did the team lose?', None),
            ('A football team played 16 games last season and won 75% of them. They did not tie any games. How many games did the team lose?', F(4)),
            ('A football team played 16 games last season and won 75% of them. They do not tie any games. How many games did the team lose?', None),
            ('A football team played 16 games last season and won 75% of them. They did not tie any matches. How many games did the team lose?', None),
            ('A football team won half of their games, lost a quarter of their games, and tied the rest. If they played 16 games in a season, how many games did they lose?', F(4)),
            ('A football team won half of their games, lost half of their matches, and tied the rest. If they played 16 games, how many games did they win?', None),
            ('A football team played 20 of its 50 scheduled games and won 60% of them. How many games did the team win?', None),
            ('A football team won 60% of their games. How many games did they win?', None),
            ('A football team played 16 games last season and won 75% of them this season. How many games did the team win?', None),
            ('A football team played 16 games last season and won 75% of them. How many games did the soccer team win?', None),
            ('A baseball team has played 70 games and has a win percentage of 62%. How many games have they won?', None),
            ('A baseball team has won 50% of their games so far this season. If they have played 60 games, how many games have they won?', F(30)),
            ('A baseball team has won 50% of their games so far this season. If they have played 60 games, how many games did they win this season?', None),
        ])

    def test_single_event_binds_ownership_and_fraction_basis(self):
        self.expect(stock, [
            ('If Sophia has 45 marbles and she gives away 60% of them, how many marbles does she have left?', F(18)),
            ('Cheryl has 14 marbles. She gives 3 marbles to each of her 4 friends. How many marbles does Cheryl have left?', F(2)),
            ('Jacob has 45 marbles and he gives away 18 of them. How many marbles does Jacob have left?', F(27)),
            ('A pizza is divided into 10 slices. If 3 people each eat 2 slices, how many slices are left?', F(4)),
            ('A jar contains 30 marbles. One third of them are red. How many marbles are not red?', F(20)),
            ('A jar contains 30 marbles. One third of the coins are red. How many marbles are not red?', None),
            ('A jar contains 30 marbles. One third are red. How many blue marbles are there?', None),
            ('A pizza has 10 slices. If Anna eats half of the pizza, how many slices are left?', None),
            ('A pizza has 10 slices. If Anna eats half of the slices, how many slices are left?', F(5)),
            ('A pizza has 10 slices. If Anna eats a third of the slices, how many slices are left?', None),
            ('A pizza is cut into 8 equal slices. Alice took 2 slices. How many slices are left uneaten?', None),
            ('A pizza is cut into 8 equal slices. Alice ate 2 slices. How many slices are left uneaten?', F(6)),
            ('A pizza is cut into 8 equal slices. Two people each took 2 slices. How many slices are left uneaten?', None),
            ('A pizza is cut into 8 equal slices. Two people ate 2 slices each. How many slices are left uneaten?', F(4)),
            ('A pizza is cut into 8 equal slices. Alice took 2 slices. How many slices are left?', F(6)),
            ('Cheryl has 14 marbles. She gives 3 marbles to her sister. How many marbles does she have left?', None),
            ('Cheryl has 14 marbles. Adam gives away 3 marbles. How many marbles does Cheryl have left?', None),
            ('Cheryl has 14 marbles. She uses half of them. How many marbles does Cheryl have left?', None),
            ('Cheryl has 14 marbles. Gives away 3 marbles. How many marbles does Cheryl have left?', None),
            ('A bakery has 48 cupcakes for sale. If 25% of them are sold, how many cupcakes are left unsold?', F(36)),
            ('A bakery has 48 cupcakes for sale. If 25% of the cookies are sold, how many cupcakes are left unsold?', None),
            ('Jane has $30. She spends $12 on lunch. How much money does Jane have left?', F(18)),
            ('Jane has $30. She receives $12 on lunch. How much money does Jane have left?', None),
        ])

    def test_explicit_actor_action_and_reporting_bins(self):
        self.expect(relation, [
            ('If Carmen read 14 more than ten times the pages that Dylan read, and Dylan read 377 pages, how many pages did Carmen read?', F(3784)),
            ('If Tanner read 21 more than nine times the pages that Uma read, and Uma read 46 pages, how many more pages did Tanner read?', F(389)),
            ('Tanner read nine times the pages that Uma read. Uma read 46 pages. Ben read 10 pages. How many more pages did Tanner read?', None),
            ('Kim baked six times as many muffins as Jack did. Jack baked one-eighth as many muffins as Lynn. If Lynn baked 24 muffins, how many did Kim bake?', F(18)),
            ('Alice played 8 games. Bob played twice the number of games that Alice played. How many games did Alice and Bob play in total?', None),
            ("Alice played 8 games. Bob played twice the number of games that Alice played. How many games did Alice and Bob play in total, counting each person's games separately?", F(24)),
            ("Alice played 8 games. Bob played twice the number of games that Alice played. How many games did Alice and Bob play in total, counting each person's matches separately?", None),
            ('Bob played twice the number of games that Alice played. Alice played 8 games. How many games did Bob play?', F(16)),
            ('James caught 15 fish on Monday. On Tuesday, he caught twice as many fish as he caught on Monday. How many fish did he catch on Tuesday?', F(30)),
            ('A shop sold 75 shirts on Monday. On Tuesday, they sold twice as many shirts as they did on Monday. On Wednesday, they sold 20% more than they did on Tuesday. How many shirts did they sell on Wednesday?', F(180)),
            ('Juan bought 3 boxes of strawberries on Monday. On Tuesday, he bought 4 times that amount and on Wednesday he bought 2.25 times the amount he bought on Tuesday. How many boxes of strawberries did Juan buy on these three days?', F(42)),
            ('A bakery sold 40 pies on Wednesday and 60 pies on Thursday. On Friday, they sold 2/3 as many pies as they did on Thursday. How many pies did the bakery sell on Thursday and Friday combined?', F(100)),
            ('A bakery sold 40 pies on Wednesday. On Friday, they sold 2/3 as many pies as they did on Thursday. How many pies did the bakery sell on Thursday and Friday combined?', None),
            ('A bakery sold 40 pies on Wednesday. On Thursday, it sold twice as many. How many pies did the bakery sell on Thursday and Thursday combined?', None),
            ('Leo packed 10 boxes on the first day. On the second day, he packed 2 boxes more than the day before. How many boxes did Leo pack during these two days?', F(22)),
            ('Leo had 10 boxes on the first day. On the second day, he had 2 boxes more than the day before. How many boxes did Leo have during these two days?', None),
            ('Leo packed 10 boxes on Monday. On Wednesday, he packed 2 boxes more than Monday. How many boxes did Leo pack during these three days?', None),
            ('Leo packed 10 boxes on Monday. On Tuesday, Adam packed 2 boxes more than Leo did on Monday. How many boxes did Leo pack on Tuesday?', None),
            ('Leo packed 10 boxes on Monday. On Tuesday, he packed 2 boxes more than he sold on Monday. How many boxes did Leo pack on Tuesday?', None),
            ('Leo packed 10 boxes on Monday. On Tuesday, he packed 2 boxes more than Monday. How many bags did Leo pack on Tuesday?', None),
            ('Leo packed 10 boxes on Monday. On Tuesday, he packed 2 boxes more than Monday. How many boxes did Leo pack by Tuesday?', None),
        ])

    def test_appositive_names_and_the_scope_of_offsets(self):
        self.expect(relation, [
            ('Eli drew 3 more than four times as many circles as his friend Maya. Maya drew 8 circles. How many did Eli draw?', F(35)),
            ('Eli drew 3 more than four times as many circles as his friend, Maya. Eli drew 35 circles. How many circles did Maya draw?', F(8)),
            ('Eli drew 3 fewer than four times as many circles as his friend Maya. Maya drew 8 circles. How many circles did Eli draw?', F(29)),
            ('Eli drew four times as many circles as his friend Maya did, plus 3 circles. Maya drew 8 circles. How many circles did Eli draw?', F(35)),
            ('Eli drew four times plus three as many circles as his friend Maya. Maya drew 8 circles. How many circles did Eli draw?', None),
            ('Eli drew 3 more than four times as many circles as his friend Maya did, plus 3 circles. Maya drew 8 circles. How many circles did Eli draw?', None),
            ('Eli drew four times as many circles as his friend Maya did, plus 3 apples. Maya drew 8 circles. How many circles did Eli draw?', None),
            ('Eli drew three-fourths as many circles as his friend Maya. Maya drew 16 circles. How many circles did Eli draw?', F(12)),
            ('Eli drew four times as many circles as his friend Eli. Eli drew 8 circles. How many circles did Eli draw?', None),
            ('Eli drew four times as many circles as his friend. Maya drew 8 circles. How many circles did Eli draw?', None),
            ('Daniel won three-fourths as many soccer games as his friend, Max. Max won 20 games. How many games did Daniel win?', None),
            ('If Lily has twice as many dolls as her sister Lucy, and Lucy has 4 dolls, how many dolls does Lily have?', F(8)),
        ])

    def test_legacy_shared_reading_is_not_a_unique_page_count(self):
        shape = 'Jake read 20 more pages than Leah. If Leah read 60 pages, how many pages did Jake and Leah read in total?'
        claim = legacy_joint_reading_claim(shape)
        self.assertIsNotNone(claim)
        self.assertIsNone(claim.expected)
        stated = 'Jake read 20 more pages than Leah. Leah read 60 pages. Together, they read 140 pages. How many pages did Jake and Leah read in total?'
        self.assertEqual(v6_relative(stated).expected, F(140))
        for prompt in (
            stated,
            'Jake read 20 more pages than Leah. If Leah read 0 pages, how many pages did Jake and Leah read in total?',
            'Jake read 20 more pages than Leah. If Leah read 60 pages, how many pages did Jake read?',
            "Jake read 20 more pages than Leah. Leah read 60 pages. How many pages did Jake and Leah read in total, counting each person's pages separately?",
            'Jake read 20 more pages of a history book than Leah read of a science book. If Leah read 60 pages, how many pages did Jake and Leah read in total?',
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(legacy_joint_reading_claim(prompt))

    def test_recipes_bind_output_unit_actor_and_yield(self):
        self.expect(recipe, [
            ('A recipe calls for 2/3 cups of sugar and makes 20 cookies. How much sugar will be needed to make 50 cookies?', F(5, 3)),
            ('A recipe for cookies calls for 2 cups of sugar to make 24 cookies. How much sugar is needed to make 36 cookies using the same recipe?', F(3)),
            ('A cake recipe calls for 3 eggs for every 2 cups of flour. If Jane needs 6 cups of flour, how many eggs will she need?', F(9)),
            ('A recipe calls for 2 cups of flour for every 3 eggs. If you need to use 6 eggs, how much flour will you need?', F(4)),
            ('A recipe calls for 2 cups of flour for every 3 eggs. If you only have 6 eggs, how much flour will you need?', None),
            ('A recipe calls for 2 cups of sugar and makes 12 cookies. How much sugar will be needed to make 24 muffins?', None),
            ('A recipe calls for 2 cups of sugar and makes 12 cookies. How many grams of sugar will be needed to make 24 cookies?', None),
            ('A recipe calls for 2 cups of sugar and 1 cup of flour to make 12 cookies. How much sugar and flour are needed to make 24 cookies?', None),
            ('A recipe calls for 2 cups of sugar and makes 12 cookies. Jane wants to make 24 cookies. How much sugar will Sam need?', None),
            ('A recipe calls for 2 cups of flour and 1 cup of sugar to make 12 cookies. How many cups of sugar are needed to make 60 cookies?', F(5)),
            ('A recipe calls for 2 cups of flour to make 1 dozen cookies. How much flour is needed to make 6 cookies?', F(1)),
            ('A recipe calls for 2 cups of flour. Sarah has 1 and a half cups. How much more flour does she need to complete the recipe?', F(1, 2)),
            ('A recipe calls for 2 cups of flour and 3 cups of sugar. Sarah has 1 cup of sugar. How much more flour does she need to complete the recipe?', None),
            ('A recipe calls for 3/4 cup of sugar for every 2 cups of flour. How much sugar is needed for a recipe that calls for 8 cups of flour?', F(3)),
        ])

    def test_tool_and_capacity_semantics(self):
        self.expect(recipe, [
            ('Jane needs to measure 3/4 cup of flour. She is using a 1/4-cup scoop. How many scoops of flour does Jane need?', F(3)),
            ('Jane needs to measure 3/4 cup of flour. She is using a 1/2-cup scoop. How many scoops of flour does Jane need?', None),
            ('Jane needs to measure 3/4 cup of flour. She is using a 1/2-cup scoop. How many scoops of flour does Jane need if the final fill can be partial?', F(2)),
            ('A tank can hold 40 liters. If the tank is 75% filled with water, how many liters of water are in the tank?', F(30)),
            ('A tank can hold 40 liters. If the tank is 75% filled with water, how many gallons of water are in the tank?', None),
            ('A tank has 40 liters of water. If the tank is 75% filled with water, how many liters of water are in the tank?', None),
            ('A tank can hold 40 liters. If the tank is 75% full, how many liters of water are in the tank?', None),
            ('A water tank can hold 200 liters of water. If it is currently 60% full, how many liters of water are in the tank?', F(120)),
            ('A water tank can hold 300 liters of water. It is currently filled to 80% of its capacity. How many liters of water are needed to fill the tank completely?', F(60)),
            ('A tank can hold 200 liters of water. If it is already filled with 150 liters of water, how much more water can it hold?', F(50)),
            ('A water tank can hold 100 liters of water. The fish tank is half full of water. How many liters of water are in the water tank?', None),
            ('A water tank can hold 100 liters of water. The tank is half full of water. How many liters of water are in the water tank?', F(50)),
            ('A water tank can hold 100 liters of water. The water tank is half full of water. How many liters of water are in the fish tank?', None),
            ('A recipe calls for 2 cups of sugar. If you only have a quarter cup measuring cup, how many times do you need to fill the measuring cup to get 2 cups?', F(8)),
            ('A recipe calls for 2 cups of sugar. If you only have a quarter cup measuring cup, how many times do you need to fill the measuring cup to get 3 cups?', None),
        ])

    def test_recipe_conversion_binds_rate_ingredient_and_direction(self):
        self.expect(recipe, [
            ('A recipe calls for 2 1/2 cups of flour. If there are 16 tablespoons in a cup, how many tablespoons of flour are needed?', F(40)),
            ('A recipe calls for 8 tablespoons of flour. If there are 16 tablespoons in a cup, how many cups of flour are needed?', F(1, 2)),
            ('A recipe calls for 2 1/2 cups of flour. If there are 16 tablespoons in a cup, how many tablespoons of sugar are needed?', None),
            ('A recipe calls for 2 1/2 cups of flour. If there are 16 tablespoons of sugar in a cup of sugar, how many tablespoons of flour are needed?', None),
            ('A recipe calls for 2 1/2 cups of flour. If there are 0 tablespoons in a cup, how many tablespoons of flour are needed?', None),
            ('A recipe calls for 2 1/2 cups of flour. If a cup holds 8 ounces, how many ounces of flour are needed?', None),
            ('A recipe calls for 2 1/2 cups of flour. If one cup of flour equals 120 grams of flour, how many grams of flour are needed?', F(300)),
        ])
        prompt = 'A recipe calls for 2/3 cup of flour. If a cup holds 16 tablespoons, how many tablespoons of flour are needed?'
        claim = recipe(prompt)
        self.assertEqual(claim.expected, F(32, 3))
        for actual, status in (('32 / 3', 'agreed'), ('10.66', 'ambiguous'), ('10.65', 'wrong')):
            response = f'```python\ndef solution():\n    return {actual}\n```'
            result = compare_quantity_return(response, claim.expected, discrete=False, decimal_truncation=True)
            self.assertEqual(result, status)
