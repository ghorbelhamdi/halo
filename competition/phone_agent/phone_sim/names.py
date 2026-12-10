"""First names, surnames and the look-alike surname pairs. Kept as written for v1.1 (names are labels, not
prose); pools.py tags them train or held out by hash rank. Invented people only: any name is a first name
from one list next to a surname from another."""

FIRST = """Abel Adina Aiko Aksel Alba Alma Amira Ana Anders Anton Ariel Arno Asha Beata Bianca Bodil Boris
Bruno Carla Cato Celia Chidi Ciro Clara Cora Cosmo Cyril Daan Dana Daria Dario Davor Delia Dmitri Dovi
Edgar Elin Elio Elsa Emil Emre Enya Esme Ewan Fabio Farah Fatima Felix Flora Freya Gaia Gideon Gita
Goran Greta Gus Hale Hamid Hana Hedda Heidi Hugo Ida Ignac Ilan Imke Ines Iris Isak Ivo Jana Jarek Jonas
Joon Jorja Jun Juno Karim Kaspar Kaya Keir Kirsi Kofi Lars Leila Lena Leon Levi Lidia Linnea Lior Lotte
Luca Luz Mads Maeve Malik Marco Marek Marta Mateo Maya Milan Mina Mira Nadia Naoki Neha Nico Nika Nils
Noel Nora Odile Olga Omar Orla Oskar Otis Pavel Pedro Petra Pia Piotr Priya Quinn Rafa Ragna Ravi Rhea
Roan Rosa Runa Sam Saskia Selma Senna Sigrid Silas Stefan Sunita Taavi Talia Tara Tessa Theo Timo
Tomas Tove Udo Ulla Uma Valen Vera Vesna Viktor Vince Wanda Willa Xavi Yael Yara Yorick Yuki Yusuf
Zara Zeno Zoe Zofia Zuri Adebayo Folake Chiamaka Emeka Ngozi Kwame Akosua Abena Kwabena Efua Kojo Amadou
Aminata Fatou Ousmane Mariama Ibrahima Seydou Babajide Temitope Olumide Chinedu Obinna Uchenna Nkechi
Ifeoma Adaeze Yetunde Kehinde Sekou Kadiatou Binta Lamine Modou Dzifa Selorm Edem Kwesi Adwoa Nnamdi
Wanjiru Njeri Wambui Achieng Akinyi Omondi Baraka Imani Neema Juma Rehema Zawadi Makena Nyokabi Tigist
Selam Dawit Meron Yonas Hiwot Mekdes Hodan Farhiya Abdi Nasra Mukami Nakato Mugisha Chebet Cherono Thabo
Sipho Nomvula Lerato Zanele Themba Ayanda Lindiwe Bongani Thandiwe Mpho Kagiso Tumelo Palesa Sizwe
Thulani Nokuthula Farai Tatenda Rudo Chipo Nyasha Tapiwa Kudzai Rufaro Tsitsi Lwazi Naledi Karabo
Refilwe Dineo Tshepo Tariq Samir Nour Rania Yasmin Hassan Bilal Zayd Idris Rashid Salma Huda Dalia Rami
Fadi Ziad Nabil Jamila Rasha Wael Majid Faisal Reem Hiba Ghada Mounir Youssef Driss Souad Khadija Imane
Nizar Dariush Shirin Parisa Babak Kian Navid Arash Roya Ladan Farhad Behnaz Kaveh Golnar Nasrin Omid
Parviz Bahar Mehrdad Azadeh Elif Burak Selin Mert Ayse Zeynep Kerem Defne Ebru Serkan Tolga Gizem Onur
Baris Aylin Hakan Esra Ilkay Cansu Emine Murat Pinar Tugba Oguz Umut Arjun Kavya Ananya Rohan Aditi
Vikram Meera Lakshmi Karthik Divya Nikhil Deepa Sanjay Swati Anjali Harpreet Gurpreet Simran Manpreet
Arnav Ishaan Tanvi Shreya Abhishek Suresh Lalitha Murugan Senthil Thenmozhi Anbu Selvi Vasanth Bhavna
Hiral Jignesh Nirav Falguni Sneha Aniket Prachi Sourav Ankita Debashis Sudipta Joydeep Arif Faraz
Shabnam Zubair Nimal Chaminda Dilani Kasun Tharindu Bishnu Sushila Pemba Usha Girish Radhika Vinod
Nandini Sreeja Anoop Manoj Shalini Xiaoling Jian Xiu Zhen Qiang Jing Xiaoyu Haoran Zihan Yifan Ruoxi
Jiahui Zhiwei Shufen Liwen Chunhua Huiying Junjie Xinyi Yuxuan Mingyu Tingting Haruto Aoi Sota Hinata
Riku Kenji Takumi Natsuki Haruka Daiki Akane Yuto Misaki Kazuki Tomoko Hiroshi Minami Chihiro Masato
Minjun Seoyeon Jiwoo Hyejin Dohyun Jiho Soyeon Eunji Yerin Minseo Junho Seojun Haeun Jisu Sungmin
Hyunwoo Eunbi Linh Minh Thanh Huong Phuong Quang Tuan Hieu Ngoc Khanh Thao Vinh Nhung Hanh Thuy Diep
Somchai Malee Nattapong Siriporn Kanya Arthit Narong Kittisak Waraporn Supatra Chanida Anong Rattana
Maricel Rowena Dindo Rodel Arnel Analyn Jomar Mylene Ligaya Dalisay Bayani Mayumi Jonel Agus Dewi Putri
Budi Wahyu Rina Eko Indah Bambang Wulan Ayu Rizky Fitri Hendra Yudi Ratna Siti Intan Aiman Nurul Hafiz
Syafiq Aqila Farhana Amirul Haziq Nabila Puteri Danial Aroha Wiremu Rangi Kiri Nikau Anahera Manaia
Ihaia Rawiri Mereana Tamati Huia Ngaire Sione Mele Tevita Malia Sefa Lupe Viliami Siosaia Leilani Keoni
Kalani Makoa Iolana Noelani Kawika Nalani Litia Ximena Valentina Camila Joaquin Renata Itzel Esteban
Marisol Rodrigo Leticia Agustina Facundo Milagros Gonzalo Amparo Begona Iker Ainhoa Aitor Nerea Xabier
Iratxe Joao Rafaela Leandro Caio Jandira Valdir Nayeli Citlali Xochitl Nuria Jordi Arantxa Uxia Breixo
Catarina Goncalo Margarida Bogdan Milena Zoran Dragana Jelena Svetlana Radek Agnieszka Krzysztof
Wojciech Malgorzata Vaclav Zdenka Lubomir Yaroslav Oksana Taras Nadezhda Galina Lyudmila Dobromir
Ljiljana Snezana Dusan Kalina Tsvetan Desislava Bozena Zbigniew Zuzana Aiste Gintaras Ruta Vytautas
Jurgis Egle Dainius Laima Rimantas Austeja Ilze Liga Kristaps Aigars Baiba Triin Kadri Tiit Liis Piret
Margus Solveig Torstein Ragnhild Eirik Sindre Astrid Halvard Ingrid Kjell Sunniva Vidar Ylva Dagny
Hjalmar Tuva Brynjar Gudrun Aino Eero Lauri Aleksi Signe Thorvald Bjarni Sigrun Katla Vigdis Arnhild
Steinar Siobhan Niamh Aoife Ciaran Oisin Padraig Saoirse Eilidh Ruairi Cormac Fionn Mairead Deirdre Aled
Cerys Dafydd Iolo Morwenna Tamsin Ailsa Morag Catriona Ffion Eluned Seren Erwan Maiwenn Eleni Dimitris
Yiannis Katerina Nikos Sotiris Vasiliki Despina Stavros Chrysa Fotini Spyros Ioanna Kostas Athina Myrto
Lefteris Xanthi Tamar Eitan Yonatan Avital Shira Moshe Rivka Hadas Noam Ofer Itai Michal Dvora Shai Liat
Gilad Ronit Amitai Nadav Efrat Osnat Armen Anahit Hovhannes Narine Tigran Lusine Gohar Vardan Aram
Siranush Hasmik Arsen Levan Nino Giorgi Ketevan Lasha Tamuna Irakli Zurab Gvantsa Natia Vakhtang Aigerim
Dauren Aruzhan Yerlan Gulnara Timur Dilnoza Bakhtiyor Shahnoza Rustam Farrukh Azamat Aibek Kanat Saule
Asel Ainura Bolat Madina Feruza Jasur Sherzod Nilufar Batbayar Temuulen Saruul Bolormaa Tsetseg Gansukh
Sardor Sanjar Dilshod Delroy Kemar Odane Jodian Shamar Kadeem Akeem Keisha Tamika Shanelle Nadege Ketly
Fabiola Yanelis Yordan Yuniel Yaritza Maryse Lisandra Errol Ayelen Rayen Millaray Inti Aslak Biret
Risten Maret Siku""".split()
FIRST = sorted(set(FIRST))

LAST = """Fischer Silva Costa Novak Haddad Lindqvist Moreau Tanaka Okafor Brandt Castell Dufour Ekberg Farrow
Galvan Hartono Ivers Jelinek Kovac Lombardi Marchetti Nakata Oyelaran Petrov Quist Rahimi Salonen
Tavares Ulloa Varga Wexler Yamada Zeller Abadi Bergstrom Caruso Delmar Eklund Fontaine Greco Holm Ibarra
Jansen Kaplan Larue Mendel Norberg Ortega Pohl Quade Renner Sorvino Thorsen Umeh Vance Wolcott Ximenez
Yilmaz Zubiri Ashby Bellamy Corwin Dunmore Ellery Fenwick Garrick Halloran Ingram Jessup Keswick Lathrop
Merrow Nesbit Oakhurst Prewitt Adeyemi Nwosu Owusu Boateng Ndiaye Diop Ogunbiyi Okeke Chukwu Anyanwu
Nnaji Ugwu Ibekwe Afolabi Olawale Abubakar Danjuma Gyamfi Sarpong Cisse Gueye Mbaye Sarr Amoah Mwangi
Njoroge Wanjala Kiprotich Onyango Ochieng Mutua Kariuki Girma Alemu Abdullahi Warsame Nsubuga Mukasa
Okello Massawe Mollel Lyimo Shirima Nkosi Ndlovu Mahlangu Ngcobo Mthembu Sibanda Phiri Mwale Tembo
Molefe Sithole Radebe Maseko Chirwa Mudenda Sabbagh Bitar Hamdan Barakat Shalabi Amrani Bennani Alaoui
Idrissi Benali Moradi Tehrani Jafari Rostami Mirzaei Ebrahimi Shirazi Farahani Bagheri Ghorbani Demir
Celik Sahin Ozturk Dogan Ozdemir Kilic Erdem Polat Aksoy Korkmaz Cetin Tekin Bulut Keskin Simsek Sharma
Patel Iyer Nair Menon Ghosh Rao Kulkarni Deshpande Shetty Hegde Gowda Sandhu Dhillon Grewal Sidhu Bajwa
Siddiqui Mehta Desai Trivedi Pandey Mishra Tiwari Yadav Bandara Gurung Tamang Shrestha Thapa Zhao Zhou
Guo Xie Zeng Xiao Tian Jiang Cheng Shen Yeung Takahashi Watanabe Kobayashi Yoshida Sasaki Matsumoto
Inoue Kimura Hayashi Shimizu Ikeda Ishikawa Ogawa Okada Fujita Hasegawa Nishimura Fukuda Takeuchi Harada
Jeon Baek Kwon Ahn Nguyen Huynh Hoang Bui Duong Truong Dinh Boonmee Suksawat Thongchai Kaewmanee
Sangthong Rattanakul Manalo Tolentino Soriano Mercado Macaraeg Hidayat Gunawan Saputra Pratama Siregar
Nasution Lubis Hutapea Sihombing Ismail Zakaria Jamaluddin Ngata Parata Tamihana Whaanga Rewiti Paewai
Herewini Wihongi Fonoti Faleolo Taufa Fifita Havili Leota Sopoaga Kealoha Akana Mahoe Nakoa Quispe
Mamani Condori Huaman Ticona Villalobos Cardenas Echeverria Zamora Aguilar Espinoza Nascimento Barbosa
Araujo Moura Teixeira Azevedo Arrieta Iturbe Urrutia Szymanski Prochazka Horak Kuznetsov Lebedev Morozov
Volkov Tkachenko Kovalenko Juric Nikolic Markovic Djordjevic Stojanovic Dimitrov Georgiev Todorov
Angelov Pavlik Hruby Jankauskas Petrauskas Zukauskas Ozolins Liepa Krumins Jansons Sepp Kukk Rebane
Ilves Nyberg Virtanen Korhonen Nieminen Makinen Hamalainen Heikkinen Koskinen Jarvinen Lehtonen Berntsen
Sigurdsson Tanguy Morvan Riou Trelawny Tregear Mulcahy Ruane Georgiou Dimitriou Antoniou Ioannou
Oikonomou Petridis Stavrou Theodorou Kyriakou Galanis Laskaris Biton Dahan Malka Golan Shalev Amsalem
Elbaz Avetisyan Vardanyan Mkrtchyan Ghazaryan Beridze Gelashvili Maisuradze Tsiklauri Abashidze
Japaridze Giorgadze Chkheidze Tursunov Ergashev Mirzoev Nazarov Saidov Zhakupov Ganbaatar Batbold
Otgonbayar Louissaint Dorvil Celestin Exantus Brissett Persad Maharaj Ramlogan Boodram Rampersad Polanco
Peralta Almonte Tejada Begay Yazzie Tsosie Benally Somby Utsi Gaup""".split()

# pairs of surnames that read alike: the near-duplicate trap
NEAR_LAST = [("Fischer", "Fisher"), ("Meyer", "Meier"), ("Schmidt", "Schmitt"), ("Larsen", "Larson"),
             ("Petersen", "Peterson"), ("Novak", "Nowak"), ("Rossi", "Rosi"), ("Hansen", "Hanson"),
             ("Carlson", "Karlsson"), ("Nielsen", "Nilsen"), ("Kovac", "Kovacs"), ("Costa", "Costas"),
             ("Jansen", "Janssen"), ("Brandt", "Brand"), ("Varga", "Vargas"), ("Tanaka", "Tanako"),
             ("Moreau", "Moreaux"), ("Silva", "Sylva"), ("Haddad", "Hadad"), ("Olsen", "Olson"),
             ("Andersen", "Anderson"), ("Lindberg", "Lindbergh"), ("Weiss", "Weisz"),
             ("Roth", "Rother"), ("Dumont", "Dumond"), ("Keller", "Kellner"), ("Marin", "Marini"),
             ("Stein", "Steiner"), ("Bauer", "Baur"), ("Lund", "Lunde"), ("Asante", "Asanti"),
             ("Appiah", "Apiah"), ("Agyeman", "Agyemang"), ("Tetteh", "Teteh"), ("Diallo", "Djalo"),
             ("Coulibaly", "Kulibaly"), ("Fofana", "Fofanah"), ("Keita", "Keyta"),
             ("Oyewole", "Oyewale"), ("Adeleke", "Adeleye"), ("Tesfaye", "Tesfay"),
             ("Tadesse", "Tadese"), ("Wekesa", "Wekessa"), ("Dlamini", "Dhlamini"),
             ("Khumalo", "Kumalo"), ("Mokoena", "Mokwena"), ("Mansour", "Mansur"),
             ("Khoury", "Khouri"), ("Saleh", "Salih"), ("Najjar", "Najar"), ("Sadeghi", "Sadeqi"),
             ("Kazemi", "Kazimi"), ("Ahmadi", "Ahmady"), ("Ozkan", "Ozcan"),
             ("Chowdhury", "Choudhury"), ("Mukherjee", "Mukerjee"), ("Banerjee", "Banerji"),
             ("Pillai", "Pillay"), ("Naidu", "Naidoo"), ("Gupta", "Gupte"), ("Rahman", "Rehman"),
             ("Qureshi", "Kureshi"), ("Tsang", "Tseng"), ("Saito", "Saitoh"), ("Choi", "Choe"),
             ("Pham", "Phan"), ("Santoso", "Santosa"), ("Setiawan", "Setiyawan"),
             ("Nugroho", "Nugraha"), ("Othman", "Osman"), ("Bautista", "Baptista"),
             ("Gonzalez", "Gonzales"), ("Hernandez", "Hernandes"), ("Souza", "Sousa"),
             ("Pereira", "Perera"), ("Ferreira", "Ferreyra"), ("Kowalski", "Kowalsky"),
             ("Ivanov", "Ivanoff"), ("Petrovic", "Petrovich"), ("Horvat", "Horvath"),
             ("Svoboda", "Swoboda"), ("Melnyk", "Melnik"), ("Boyko", "Boiko"),
             ("Johansson", "Johanson"), ("Haugen", "Hauge"), ("Magnusson", "Magnuson"),
             ("Gallagher", "Gallacher"), ("Kavanagh", "Cavanagh"), ("Vaughan", "Vaughn"),
             ("Pritchard", "Prichard"), ("Christou", "Hristou"), ("Nikolaou", "Nicolaou"),
             ("Vlachos", "Vlahos"), ("Mizrahi", "Mizrachi"), ("Azoulay", "Azulay"),
             ("Shapira", "Shapiro"), ("Petrosyan", "Petrosian"), ("Grigoryan", "Grigorian"),
             ("Akhmetov", "Akhmedov"), ("Abdullaev", "Abdullayev"), ("Omarov", "Umarov")]
LAST = sorted(set(LAST) - set(x for pair in NEAR_LAST for x in pair))
