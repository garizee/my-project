# RAG Recommender System - Movie Database and User Profiles in Python

DIMENSIONS = [
    {"id": "ACT", "name": "Action & Adrenaline", "color": "#ff4b4b"},
    {"id": "SCI", "name": "Sci-Fi & Technology", "color": "#00d2ff"},
    {"id": "ROM", "name": "Romance & Drama", "color": "#ff6b8b"},
    {"id": "COM", "name": "Humor & Comedy", "color": "#ffbc00"},
    {"id": "MYS", "name": "Mystery & Suspense", "color": "#9b5de5"},
    {"id": "ART", "name": "Artistic & Indie", "color": "#00f5d4"},
    {"id": "FAM", "name": "Family & Heartwarming", "color": "#4caf50"},
    {"id": "DRK", "name": "Dark & Atmospheric", "color": "#3f37c9"}
]

MOVIES = [
    {
        "id": "inception",
        "title": "Inception",
        "year": 2010,
        "director": "Christopher Nolan",
        "genres": ["Sci-Fi", "Action", "Mystery"],
        "rating": 8.8,
        "synopsis": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
        "vector": [0.6, 0.9, 0.2, 0.1, 0.8, 0.5, 0.1, 0.7]
    },
    {
        "id": "interstellar",
        "title": "Interstellar",
        "year": 2014,
        "director": "Christopher Nolan",
        "genres": ["Sci-Fi", "Drama", "Family"],
        "rating": 8.7,
        "synopsis": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        "vector": [0.4, 0.95, 0.6, 0.1, 0.5, 0.6, 0.5, 0.4]
    },
    {
        "id": "the-matrix",
        "title": "The Matrix",
        "year": 1999,
        "director": "Lana Wachowski, Lilly Wachowski",
        "genres": ["Sci-Fi", "Action"],
        "rating": 8.7,
        "synopsis": "When a beautiful stranger leads computer hacker Neo to a forbidding underworld, he discovers the shocking truth--the life he knows is the elaborate deception of an evil cyber-intelligence.",
        "vector": [0.9, 0.9, 0.1, 0.1, 0.6, 0.4, 0.1, 0.8]
    },
    {
        "id": "amelie",
        "title": "Amélie",
        "year": 2001,
        "director": "Jean-Pierre Jeunet",
        "genres": ["Romance", "Comedy", "Artistic"],
        "rating": 8.3,
        "synopsis": "Amélie is an innocent and naive girl in Paris with her own sense of justice. She decides to help those around her and, along the way, discovers love.",
        "vector": [0.0, 0.1, 0.85, 0.7, 0.3, 0.9, 0.7, 0.1]
    },
    {
        "id": "before-sunrise",
        "title": "Before Sunrise",
        "year": 1995,
        "director": "Richard Linklater",
        "genres": ["Romance", "Drama", "Artistic"],
        "rating": 8.1,
        "synopsis": "A young man and woman meet on a train in Europe, and wind up spending one evening together in Vienna. Unfortunately, both know this will probably be their only night together.",
        "vector": [0.0, 0.0, 0.95, 0.4, 0.2, 0.8, 0.3, 0.1]
    },
    {
        "id": "the-dark-knight",
        "title": "The Dark Knight",
        "year": 2008,
        "director": "Christopher Nolan",
        "genres": ["Action", "Mystery", "Dark"],
        "rating": 9.0,
        "synopsis": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.",
        "vector": [0.95, 0.4, 0.3, 0.1, 0.85, 0.5, 0.1, 0.9]
    },
    {
        "id": "spirited-away",
        "title": "Spirited Away",
        "year": 2001,
        "director": "Hayao Miyazaki",
        "genres": ["Family", "Artistic", "Sci-Fi"],
        "rating": 8.6,
        "synopsis": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches, and spirits, and where humans are changed into beasts.",
        "vector": [0.3, 0.6, 0.4, 0.3, 0.5, 0.95, 0.9, 0.4]
    },
    {
        "id": "pulp-fiction",
        "title": "Pulp Fiction",
        "year": 1994,
        "director": "Quentin Tarantino",
        "genres": ["Action", "Comedy", "Artistic", "Dark"],
        "rating": 8.9,
        "synopsis": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.",
        "vector": [0.7, 0.1, 0.2, 0.6, 0.7, 0.85, 0.0, 0.8]
    },
    {
        "id": "la-la-land",
        "title": "La La Land",
        "year": 2016,
        "director": "Damien Chazelle",
        "genres": ["Romance", "Comedy", "Artistic"],
        "rating": 8.0,
        "synopsis": "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations for the future.",
        "vector": [0.2, 0.1, 0.9, 0.65, 0.2, 0.85, 0.4, 0.2]
    },
    {
        "id": "knives-out",
        "title": "Knives Out",
        "year": 2019,
        "director": "Rian Johnson",
        "genres": ["Mystery", "Comedy"],
        "rating": 7.9,
        "synopsis": "A detective investigates the death of a patriarch of an eccentric, combative family.",
        "vector": [0.3, 0.1, 0.2, 0.8, 0.9, 0.6, 0.5, 0.3]
    },
    {
        "id": "get-out",
        "title": "Get Out",
        "year": 2017,
        "director": "Jordan Peele",
        "genres": ["Mystery", "Dark", "Artistic"],
        "rating": 7.8,
        "synopsis": "A young African-American visits his white girlfriend's parents for the weekend, where his simmering uneasiness about their reception reaches a boiling point.",
        "vector": [0.4, 0.4, 0.1, 0.3, 0.9, 0.8, 0.1, 0.9]
    },
    {
        "id": "paddington-2",
        "title": "Paddington 2",
        "year": 2017,
        "director": "Paul King",
        "genres": ["Family", "Comedy"],
        "rating": 7.8,
        "synopsis": "Paddington, now happily settled with the Brown family and a popular member of the local community, picks up a series of odd jobs to buy the perfect present for his Aunt Lucy's 100th birthday, only for the gift to be stolen.",
        "vector": [0.1, 0.0, 0.3, 0.9, 0.2, 0.6, 0.98, 0.0]
    },
    {
        "id": "the-grand-budapest-hotel",
        "title": "The Grand Budapest Hotel",
        "year": 2014,
        "director": "Wes Anderson",
        "genres": ["Comedy", "Artistic", "Mystery"],
        "rating": 8.1,
        "synopsis": "A writer relates his adventures at a renowned European resort hotel between the first and second World Wars with a concierge who is wrongly framed for murder.",
        "vector": [0.2, 0.1, 0.4, 0.85, 0.6, 0.98, 0.4, 0.2]
    },
    {
        "id": "eternal-sunshine",
        "title": "Eternal Sunshine of the Spotless Mind",
        "year": 2004,
        "director": "Michel Gondry",
        "genres": ["Sci-Fi", "Romance", "Artistic"],
        "rating": 8.3,
        "synopsis": "When their relationship turns sour, a couple undergoes a medical procedure to have each other erased from their memories forever.",
        "vector": [0.1, 0.8, 0.85, 0.4, 0.6, 0.9, 0.2, 0.5]
    },
    {
        "id": "blade-runner-2049",
        "title": "Blade Runner 2049",
        "year": 2017,
        "director": "Denis Villeneuve",
        "genres": ["Sci-Fi", "Dark", "Artistic"],
        "rating": 8.0,
        "synopsis": "A young Blade Runner's discovery of a long-buried secret leads him to track down former Blade Runner Rick Deckard, who's been missing for thirty years.",
        "vector": [0.5, 0.95, 0.3, 0.0, 0.7, 0.9, 0.1, 0.85]
    },
    {
        "id": "whiplash",
        "title": "Whiplash",
        "year": 2014,
        "director": "Damien Chazelle",
        "genres": ["Drama", "Artistic", "Dark"],
        "rating": 8.5,
        "synopsis": "A promising young drummer enrolls at a cut-throat music conservatory where his dreams of greatness are mentored by an instructor who will stop at nothing to realize a student's potential.",
        "vector": [0.3, 0.0, 0.4, 0.1, 0.8, 0.9, 0.2, 0.7]
    },
    {
        "id": "parasite",
        "title": "Parasite",
        "year": 2019,
        "director": "Bong Joon Ho",
        "genres": ["Drama", "Mystery", "Dark", "Artistic"],
        "rating": 8.6,
        "synopsis": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan.",
        "vector": [0.3, 0.1, 0.2, 0.5, 0.9, 0.95, 0.2, 0.85]
    },
    {
        "id": "dune",
        "title": "Dune",
        "year": 2021,
        "director": "Denis Villeneuve",
        "genres": ["Sci-Fi", "Action", "Drama"],
        "rating": 8.0,
        "synopsis": "A noble family becomes embroiled in a war for control over the galaxy's most valuable asset while its heir is plagued by visions of a dark future.",
        "vector": [0.8, 0.9, 0.3, 0.0, 0.6, 0.8, 0.3, 0.65]
    },
    {
        "id": "spider-verse",
        "title": "Spider-Man: Into the Spider-Verse",
        "year": 2018,
        "director": "Bob Persichetti, Peter Ramsey, Rodney Rothman",
        "genres": ["Action", "Sci-Fi", "Family", "Comedy"],
        "rating": 8.4,
        "synopsis": "Teen Miles Morales becomes the Spider-Man of his universe and must join with five spider-powered individuals from other dimensions to stop a threat for all realities.",
        "vector": [0.85, 0.8, 0.3, 0.75, 0.4, 0.9, 0.8, 0.3]
    },
    {
        "id": "little-women",
        "title": "Little Women",
        "year": 2019,
        "director": "Greta Gerwig",
        "genres": ["Drama", "Romance", "Family"],
        "rating": 7.8,
        "synopsis": "Jo March reflects back and forth on her life, telling the beloved story of the March sisters - four young women, each determined to live life on her own terms.",
        "vector": [0.0, 0.0, 0.85, 0.5, 0.2, 0.75, 0.85, 0.1]
    },
    {
        "id": "silence-lambs",
        "title": "The Silence of the Lambs",
        "year": 1991,
        "director": "Jonathan Demme",
        "genres": ["Mystery", "Dark", "Action"],
        "rating": 8.6,
        "synopsis": "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer, a madman who skins his victims.",
        "vector": [0.5, 0.1, 0.1, 0.0, 0.98, 0.6, 0.0, 0.95]
    },
    {
        "id": "superbad",
        "title": "Superbad",
        "year": 2007,
        "director": "Greg Mottola",
        "genres": ["Comedy", "Romance"],
        "rating": 7.6,
        "synopsis": "Two co-dependent high school seniors are forced to deal with separation anxiety after their plan to stage a booze-soaked party goes awry.",
        "vector": [0.2, 0.0, 0.4, 0.95, 0.1, 0.3, 0.3, 0.1]
    },
    {
        "id": "se7en",
        "title": "Se7en",
        "year": 1995,
        "director": "David Fincher",
        "genres": ["Mystery", "Dark", "Action"],
        "rating": 8.6,
        "synopsis": "Two detectives, a rookie and a veteran, hunt a serial killer who uses the seven deadly sins as his motives.",
        "vector": [0.6, 0.1, 0.1, 0.0, 0.95, 0.6, 0.0, 0.98]
    },
    {
        "id": "about-time",
        "title": "About Time",
        "year": 2013,
        "director": "Richard Curtis",
        "genres": ["Romance", "Comedy", "Family", "Sci-Fi"],
        "rating": 7.8,
        "synopsis": "At the age of 21, Tim discovers he can travel in time and change what happens and has happened in his own life. His decision to make his world a better place by getting a girlfriend turns out to not be as easy as you might think.",
        "vector": [0.1, 0.5, 0.9, 0.8, 0.2, 0.6, 0.8, 0.2]
    },
    {
        "id": "mad-max",
        "title": "Mad Max: Fury Road",
        "year": 2015,
        "director": "George Miller",
        "genres": ["Action", "Sci-Fi", "Dark"],
        "rating": 8.1,
        "synopsis": "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search for her homeland with the aid of a group of female prisoners, a psychotic worshiper, and a drifter named Max.",
        "vector": [0.95, 0.7, 0.1, 0.1, 0.4, 0.8, 0.1, 0.8]
    },
    {
        "id": "truman-show",
        "title": "The Truman Show",
        "year": 1998,
        "director": "Peter Weir",
        "genres": ["Comedy", "Drama", "Sci-Fi", "Artistic"],
        "rating": 8.2,
        "synopsis": "An insurance salesman discovers his whole life is actually a reality TV show.",
        "vector": [0.2, 0.7, 0.5, 0.8, 0.5, 0.8, 0.5, 0.3]
    },
    {
        "id": "quiet-place",
        "title": "A Quiet Place",
        "year": 2018,
        "director": "John Krasinski",
        "genres": ["Sci-Fi", "Mystery", "Dark", "Family"],
        "rating": 7.5,
        "synopsis": "A family must navigate their lives in silence to avoid mysterious creatures that hunt by sound.",
        "vector": [0.4, 0.7, 0.2, 0.0, 0.85, 0.6, 0.7, 0.75]
    },
    {
        "id": "coco",
        "title": "Coco",
        "year": 2017,
        "director": "Lee Unkrich, Adrian Molina",
        "genres": ["Family", "Comedy", "Artistic"],
        "rating": 8.4,
        "synopsis": "Aspiring musician Miguel, confronted with his family's ancestral ban on music, enters the Land of the Dead to find his great-great-grandfather, a legendary singer.",
        "vector": [0.2, 0.1, 0.4, 0.75, 0.4, 0.9, 0.98, 0.2]
    },
    {
        "id": "shutter-island",
        "title": "Shutter Island",
        "year": 2010,
        "director": "Martin Scorsese",
        "genres": ["Mystery", "Dark", "Drama"],
        "rating": 8.2,
        "synopsis": "In 1954, a U.S. Marshal investigates the disappearance of a murderer who escaped from a hospital for the criminally insane.",
        "vector": [0.4, 0.2, 0.3, 0.0, 0.98, 0.7, 0.1, 0.9]
    },
    {
        "id": "her",
        "title": "Her",
        "year": 2013,
        "director": "Spike Jonze",
        "genres": ["Sci-Fi", "Romance", "Artistic"],
        "rating": 8.0,
        "synopsis": "In a near future, a lonely writer develops an unlikely relationship with an operating system designed to meet his every need.",
        "vector": [0.1, 0.9, 0.88, 0.3, 0.4, 0.88, 0.2, 0.4]
    },
    {
        "id": "ford-ferrari",
        "title": "Ford v Ferrari",
        "year": 2019,
        "director": "James Mangold",
        "genres": ["Action", "Drama", "Family"],
        "rating": 8.1,
        "synopsis": "American car designer Carroll Shelby and driver Ken Miles battle corporate interference and the laws of physics to build a revolutionary race car for Ford in order to defeat Ferrari at the 24 Hours of Le Mans in 1966.",
        "vector": [0.8, 0.2, 0.4, 0.4, 0.5, 0.6, 0.7, 0.3]
    },
    {
        "id": "the-shining",
        "title": "The Shining",
        "year": 1980,
        "director": "Stanley Kubrick",
        "genres": ["Mystery", "Dark"],
        "rating": 8.4,
        "synopsis": "A family heads to an isolated hotel for the winter where a sinister presence influences the father into violence, while his psychic son sees horrific forebodings from both past and future.",
        "vector": [0.3, 0.1, 0.1, 0.0, 0.9, 0.8, 0.2, 0.98]
    },
    {
        "id": "zootopia",
        "title": "Zootopia",
        "year": 2016,
        "director": "Byron Howard, Rich Moore",
        "genres": ["Family", "Comedy", "Mystery"],
        "rating": 8.0,
        "synopsis": "In a city of anthropomorphic animals, a rookie bunny cop and a cynical con artist fox must work together to uncover a conspiracy.",
        "vector": [0.4, 0.2, 0.2, 0.85, 0.7, 0.6, 0.9, 0.2]
    },
    {
        "id": "fight-club",
        "title": "Fight Club",
        "year": 1999,
        "director": "David Fincher",
        "genres": ["Action", "Dark", "Mystery"],
        "rating": 8.8,
        "synopsis": "An insomniac office worker and a devil-may-care soap maker form an underground fight club that evolves into much more.",
        "vector": [0.75, 0.3, 0.2, 0.4, 0.8, 0.8, 0.1, 0.85]
    },
    {
        "id": "wall-e",
        "title": "WALL-E",
        "year": 2008,
        "director": "Andrew Stanton",
        "genres": ["Sci-Fi", "Family", "Romance", "Comedy"],
        "rating": 8.4,
        "synopsis": "In the distant future, a small waste-collecting robot inadvertently embarks on a space journey that will ultimately decide the fate of mankind.",
        "vector": [0.3, 0.92, 0.75, 0.6, 0.3, 0.85, 0.9, 0.3]
    }
]

DEFAULT_PROFILES = [
    {
        "id": "sophia",
        "name": "Sophia",
        "avatar": "👩‍💻",
        "role": "The Sci-Fi Visionary",
        "interests": "Deep Sci-Fi, artificial intelligence, space travel, mind-bending conceptual mysteries.",
        "preferredGenres": ["Sci-Fi", "Mystery"],
        "dislikedGenres": ["Romance"],
        "vector": [0.3, 0.95, 0.1, 0.2, 0.8, 0.6, 0.3, 0.6],
        "history": {
            "liked": ["inception", "interstellar", "the-matrix", "blade-runner-2049"],
            "disliked": ["la-la-land"]
        }
    },
    {
        "id": "marcus",
        "name": "Marcus",
        "avatar": "👓",
        "role": "The Indie Film Critic",
        "interests": "Artistic cinematography, dark psychological drama, slow-burn mysteries, unconventional narratives.",
        "preferredGenres": ["Drama", "Artistic", "Dark"],
        "dislikedGenres": ["Family"],
        "vector": [0.2, 0.4, 0.3, 0.1, 0.8, 0.95, 0.1, 0.85],
        "history": {
            "liked": ["parasite", "whiplash", "eternal-sunshine", "her"],
            "disliked": ["paddington-2"]
        }
    },
    {
        "id": "aria",
        "name": "Aria",
        "avatar": "🌸",
        "role": "The Cozy Escapist",
        "interests": "Heartwarming stories, wholesome comedies, romance, family-friendly animation, feeling-good.",
        "preferredGenres": ["Family", "Comedy", "Romance"],
        "dislikedGenres": ["Dark"],
        "vector": [0.1, 0.2, 0.8, 0.85, 0.1, 0.6, 0.9, 0.0],
        "history": {
            "liked": ["amelie", "la-la-land", "paddington-2", "coco"],
            "disliked": ["se7en"]
        }
    },
    {
        "id": "leo",
        "name": "Leo",
        "avatar": "🏃‍♂️",
        "role": "The Thrill Seeker",
        "interests": "High-octane action, blockbusters, intense suspense, post-apocalyptic settings, fast pacing.",
        "preferredGenres": ["Action", "Mystery", "Sci-Fi"],
        "dislikedGenres": ["Romance"],
        "vector": [0.95, 0.6, 0.1, 0.3, 0.8, 0.4, 0.2, 0.7],
        "history": {
            "liked": ["the-dark-knight", "mad-max", "dune", "fight-club"],
            "disliked": ["before-sunrise"]
        }
    }
]
