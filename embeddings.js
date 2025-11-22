import { cos_sim, pipeline } from '@huggingface/transformers';

const textEmbedder = await pipeline(
  'feature-extraction',
  'Xenova/all-MiniLM-L6-v2',
  {
    dtype: 'q8',
  }
);

const imageEmbedder = await pipeline(
  'image-feature-extraction',
  'Xenova/clip-vit-base-patch32',
  {
    dtype: 'q8',
  }
);

async function embedText(text) {
  return await textEmbedder(text, { pooling: 'mean', normalize: true }).then(
    (t) => t.tolist()[0]
  );
}

async function embedImage(image) {
  return await imageEmbedder(image, { pooling: 'cls', normalize: true }).then(
    (t) => t.tolist()[0]
  );
}

console.log(cos_sim(await embedText('king'), await embedText('queen')));
console.log(cos_sim(await embedText('king'), await embedText('woman')));
console.log(cos_sim(await embedText('king'), await embedText('man')));
console.log('=======================');
console.log(cos_sim(await embedText('France'), await embedText('Italy')));
console.log(cos_sim(await embedText('France'), await embedText('China')));
console.log(cos_sim(await embedText('France'), await embedText('pizza')));
console.log(cos_sim(await embedText('Italy'), await embedText('pizza')));

const babyHippoImage =
  'https://i.natgeofe.com/n/74c229e3-4ff7-49d5-bcfd-75e0033816f0/NationalGeographic_1148167.jpg';

const babyHippoImage2 =
  'https://www.kget.com/wp-content/uploads/sites/2/2020/05/PHippo_003_Web.jpg?w=1280';

const catImage =
  'https://images.squarespace-cdn.com/content/v1/607f89e638219e13eee71b1e/1684821560422-SD5V37BAG28BURTLIXUQ/michael-sum-LEpfefQf4rU-unsplash.jpg';

const catImage2 =
  'https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Cat_August_2010-4.jpg/1200px-Cat_August_2010-4.jpg';

const trainImage =
  'https://img.jagranjosh.com/images/2024/January/2912024/train-route.webp';

const carImage =
  'https://article.images.consumerreports.org/image/upload/w_652,f_auto,q_auto,ar_16:9,c_lfill/v1731947043/prod/content/dam/CRO-Images-2024/Cars/CR-Cars-InlineHero-10-Most-Satisfying-Cars-and-SUVs-1124';

console.log(
  cos_sim(await embedImage(babyHippoImage), await embedImage(babyHippoImage2))
);

console.log(
  cos_sim(await embedImage(babyHippoImage), await embedImage(catImage))
);

console.log(cos_sim(await embedImage(catImage), await embedImage(catImage2)));

console.log(
  cos_sim(await embedImage(babyHippoImage), await embedImage(trainImage))
);

console.log(cos_sim(await embedImage(catImage), await embedImage(trainImage)));

console.log(cos_sim(await embedImage(trainImage), await embedImage(carImage)));
