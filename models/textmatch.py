import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoConfig,
)
class RepresentationBasedModel(nn.Module):
    def __init__(
            self, 
            loss_name: str,
            model_name: str,
            is_siam: bool = True,
            num_labels: int = None,
            pretrained_model_name_or_path: str = None,
            pooling: str = None,
            is_from_pretrained: bool = False,
            embed_dim: int = None,
            vocab_size: int = None,

    ):
        super(RepresentationBasedModel, self).__init__()
        
        self.pooling = pooling
        if 'bert' in model_name or model_name == 'pretrained-sentence-transformer':
            if 'avg' == pooling:
                print('*** Pooling: Average')
            elif 'max' == pooling:
                print('*** Pooling: Max')
            elif 'cls' == pooling:
                print('*** Pooling: [CLS]')
            else:
                exit()

        self.is_siam = is_siam
        self.model_name = model_name
        if 'bert' in model_name:
            if is_siam:
                print("*** Model architecture: Siamese")
                if is_from_pretrained:
                    print("*** BERT/Roberta Model from pre-trained")
                    self.encoder = AutoModel.from_pretrained(pretrained_model_name_or_path)
                    hidden_size = self.encoder.config.hidden_size
                else:
                    print("*** BERT/Roberta Model from scratch")
                    config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
                    self.encoder = AutoModel.from_config(config=config)
                    hidden_size = self.encoder.config.hidden_size
            else:
                print("*** Model architecture: Seperate")
                if is_from_pretrained:
                    print("*** BERT/Roberta Model from pre-trained")
                    self.text_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path)
                    self.prompt_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path)
                    hidden_size = self.text_encoder.config.hidden_size
                else:
                    print("*** BERT/Roberta Model from scratch")
                    config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
                    self.text_encoder = AutoModel.from_config(config)
                    self.prompt_encoder = AutoModel.from_config(config)
                    hidden_size = self.text_encoder.config.hidden_size
        elif 'textcnn' == model_name:
            assert embed_dim and vocab_size, 'You should set \'embed_dim\' and \'vocab_size\' when using TextCNN as encoder'
            if is_siam:
                print("*** Model architecture: Siamese")
                self.encoder = TextCNN(
                    embed_dim=embed_dim,
                    vocab_size=vocab_size,
                )
                print("*** TextCNN from scratch")
                hidden_size = self.encoder.feature_dim
            else:
                print("*** Model architecture: Seperate")
                self.text_encoder = TextCNN(
                    embed_dim=embed_dim,
                    vocab_size=vocab_size,
                )
                self.prompt_encoder = TextCNN(
                    embed_dim=embed_dim,
                    vocab_size=vocab_size,
                )
                print("*** TextCNN from scratch")
                hidden_size = self.text_encoder.feature_dim
        elif 'pretrained-sentence-transformer' == model_name:
            assert (not is_siam), 'You should use sep architecure, when using sentecne transformer!'
            print("*** Model architecture: Sep")
            self.text_encoder = AutoModel.from_pretrained(
                pretrained_model_name_or_path
            )
            hidden_size = self.text_encoder.config.hidden_size
            for p in self.text_encoder.parameters():
                p.requires_grad = False
            print('*** Text encoder: sentence transformer frozen')
            # config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
            # self.prompt_encoder = AutoModel.from_config(config)
            textcnn = TextCNN(
                embed_dim=embed_dim,
                vocab_size=vocab_size
            )
            self.prompt_encoder = nn.Sequential(
                textcnn,
                nn.Linear(textcnn.feature_dim, hidden_size)
            )
            print('*** Prompt encoder: TextCNN from scratch')


        
        self.loss_name = loss_name
        if loss_name == 'classification':
            self.loss = SoftmaxLoss(
                sentence_embedding_dimension=hidden_size,
                num_labels=num_labels,
            )
        if loss_name == 'regression':
            self.loss = MSELoss(
                sentence_embedding_dimension=hidden_size,
            )
        if loss_name == 'CosSimilarity':
            self.loss = CosSimilarity()

    def forward(self, input_ids_text, input_ids_prompt, attention_mask_text, attention_mask_prompt, labels=None):
        '''
        args:
            attention_mask_text: (bs, seq_len)
            attention_mask_prompt: (bs, seq_len)
        '''
        if  'bert' in self.model_name:
            if self.is_siam:
                text_word_embeds = self.encoder(input_ids_text, attention_mask_text).last_hidden_state # (bs, seq_len, hidden_size)
                prompt_word_embeds = self.encoder(input_ids_prompt, attention_mask_prompt).last_hidden_state # (bs, seq_len, hidden_size)
            else:
                text_word_embeds = self.text_encoder(input_ids_text, attention_mask_text).last_hidden_state
                prompt_word_embeds = self.prompt_encoder(input_ids_prompt, attention_mask_prompt).last_hidden_state

            if 'avg' == self.pooling:
                text_sent_embeds = self.avg_pooling(
                    input_features=text_word_embeds,
                    attention_mask=attention_mask_text,
                )
                prompt_sent_embeds = self.avg_pooling(
                    input_features=prompt_word_embeds,
                    attention_mask=attention_mask_prompt,
                )
            elif 'max' == self.pooling:
                text_sent_embeds = self.max_pooling(
                    input_features=text_word_embeds,
                    attention_mask=attention_mask_text,
                )
                prompt_sent_embeds = self.max_pooling(
                    input_features=prompt_word_embeds,
                    attention_mask=attention_mask_prompt,
                )
        elif self.model_name == 'textcnn':
            if self.is_siam:
                text_sent_embeds = self.encoder(
                    input_ids_text,
                )
                prompt_sent_embeds = self.encoder(
                    input_ids_prompt,
                )
            else:
                text_sent_embeds = self.text_encoder(input_ids_text)
                prompt_sent_embeds = self.prompt_encoder(input_ids_prompt)
        elif self.model_name == 'pretrained-sentence-transformer':
            # exit()
            text_word_embeds = self.text_encoder(
                input_ids_text,
                attention_mask_text,
            ).last_hidden_state
            # print(text_word_embeds)
            # exit()
            if 'avg' == self.pooling:
                text_sent_embeds = self.avg_pooling(
                    input_features=text_word_embeds,
                    attention_mask=attention_mask_text,
                )
            elif 'max' == self.pooling:
                text_sent_embeds = self.max_pooling(
                    input_features=text_word_embeds,
                    attention_mask=attention_mask_text,
                )
            # textcnn
            prompt_sent_embeds = self.prompt_encoder(
                input_ids_prompt,
            )
            # sentence transformer
            # prompt_word_embeds = self.prompt_encoder(
            #     input_ids_prompt,
            #     attention_mask_prompt,
            # ).last_hidden_state
            # print(text_word_embeds)
            # exit()
            # if 'avg' == self.pooling:
            #     prompt_sent_embeds = self.avg_pooling(
            #         input_features=prompt_word_embeds,
            #         attention_mask=attention_mask_prompt,
            #     )
            # elif 'max' == self.pooling:
            #     prompt_sent_embeds = self.max_pooling(
            #         input_features=prompt_word_embeds,
            #         attention_mask=attention_mask_prompt,
            #     )
            


        if labels is not None:
            logits, loss = self.loss(
                u=text_sent_embeds,
                v=prompt_sent_embeds,
                labels=labels,
            )
            return logits, loss     
        else:
            logits = self.loss(
                u=text_sent_embeds,
                v=prompt_sent_embeds,
            )
            return logits

    def avg_pooling(self, input_features, attention_mask):
        '''Average pooling
        args:
            input_features: (bs, seq_len, hidden_size)
            attention_mask: (bs, seq_len)
        '''
        length = torch.sum(attention_mask, dim=-1).unsqueeze(-1)
        sent_features = torch.sum(input_features * attention_mask.unsqueeze(-1), dim=1) / length
        return sent_features

    def max_pooling(self, input_features, attention_mask):
        '''Max pooling
        args:
            input_features: (bs, seq_len, hidden_size)
            attention_mask: (bs, seq_len)
        '''
        sent_features = torch.max(input_features, dim=1)[0]
        return sent_features


class SoftmaxLoss(nn.Module):
    ''' This loss was used == our SBERT publication (https://arxiv.org/abs/1908.10084) to train the SentenceTransformer
    model on NLI data. It adds a softmax classifier on top of the output of two transformer networks.
    
    :param model: SentenceTransformer model
    :param sentence_embedding_dimension: Dimension of your sentence embeddings
    :param num_labels: Number of diffenrent labels
    :param concatenation_sent_rep: Concatenate vectors u, v for the softmax classifier?
    :param concatenation_sent_difference: Add abs(u-v) for the softmax classifier?
    :param concatenation_sent_multiplication: Add u*v for the softmax classifier
    :param loss_fct: Optional: Custom pytorch loss function. If not set, uses nn.CrossEntropyLoss()
    '''
    def __init__(self,
                sentence_embedding_dimension: int,
                num_labels: int,
                concatenation_sent_rep: bool = True,
                concatenation_sent_difference: bool = True,
                concatenation_sent_multiplication: bool = False,
                loss_fct = nn.CrossEntropyLoss()) -> None:
        super(SoftmaxLoss, self).__init__()
        self.num_labels = num_labels
        self.concatenation_sent_rep = concatenation_sent_rep
        self.concatenation_sent_difference = concatenation_sent_difference
        self.concatenation_sent_multiplication = concatenation_sent_multiplication

        num_vectors_concatenated = 0
        if concatenation_sent_rep:
            num_vectors_concatenated += 2
        if concatenation_sent_difference:
            num_vectors_concatenated += 1
        if concatenation_sent_multiplication:
            num_vectors_concatenated += 1
        print("*** Softmax loss: #Vectors concatenated: {}".format(num_vectors_concatenated))
        self.classifier = nn.Linear(num_vectors_concatenated * sentence_embedding_dimension, num_labels)
        self.loss_fct = loss_fct
    
    def forward(self, u, v, labels=None):
        vectors_concat = []
        if self.concatenation_sent_rep:
            vectors_concat.append(u)
            vectors_concat.append(v)

        if self.concatenation_sent_difference:
            vectors_concat.append(torch.abs(u-v))
        
        if self.concatenation_sent_multiplication:
            vectors_concat.append(u*v)

        features = torch.cat(vectors_concat, 1)

        logits = self.classifier(features)
        
        if labels is not None:
            loss = self.loss_fct(
                logits,
                labels.view(-1)
            )
            return logits, loss
        else:
            return logits
        
class MSELoss(nn.Module):
    def __init__(self,
                sentence_embedding_dimension: int,
                concatenation_sent_rep: bool = True,
                concatenation_sent_difference: bool = True,
                concatenation_sent_multiplication: bool = False,
                loss_fct = nn.MSELoss()) -> None:
        super(MSELoss, self).__init__()
        self.concatenation_sent_rep = concatenation_sent_rep
        self.concatenation_sent_difference = concatenation_sent_difference
        self.concatenation_sent_multiplication = concatenation_sent_multiplication

        num_vectors_concatenated = 0
        if concatenation_sent_rep:
            num_vectors_concatenated += 2
        if concatenation_sent_difference:
            num_vectors_concatenated += 1
        if concatenation_sent_multiplication:
            num_vectors_concatenated += 1
        print("*** Mse loss: #Vectors concatenated: {}".format(num_vectors_concatenated))
        self.classifier = nn.Sequential(
            nn.Linear(num_vectors_concatenated * sentence_embedding_dimension, 1),
            nn.Sigmoid(),
        )
        self.loss_fct = loss_fct
    
    def forward(self, u, v, labels=None):
        vectors_concat = []
        if self.concatenation_sent_rep:
            vectors_concat.append(u)
            vectors_concat.append(v)

        if self.concatenation_sent_difference:
            vectors_concat.append(torch.abs(u-v))
        
        if self.concatenation_sent_multiplication:
            vectors_concat.append(u*v)

        features = torch.cat(vectors_concat, 1)

        output = self.classifier(features)
        
        if labels is not None:
            loss = self.loss_fct(
                output.view(-1),
                labels,
            )
            return output, loss
        else:
            return output

class CosSimilarity(nn.Module):
    def __init__(self, loss_fct=nn.MSELoss(), *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.loss_fct = loss_fct
    def forward(self, u, v, labels=None):
        cos_sim = torch.cosine_similarity(
            x1=u,
            x2=v,
            dim=-1
        )
        if labels is not None:
            return cos_sim, self.loss_fct(
                cos_sim.view(-1),
                labels
            )
        else:
            return cos_sim

class InteractionBasedModel(nn.Module):
    def __init__(self,
                 model_name: str,
                 loss_name: str,
                 is_from_pretrained: bool = False,
                 pretrained_model_name_or_path: str = None,
                 pooling: str = None,
                 num_labels: int = None,
                 embed_dim: int = None,
                 vocab_size: int = None,
                 ):
        super(InteractionBasedModel, self).__init__()

        self.model_name = model_name
        if 'bert' in model_name:
            if is_from_pretrained:
                self.encoder = AutoModel.from_pretrained(pretrained_model_name_or_path)
                print('*** BERT model from pretrained')
            else:
                config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
                self.encoder = AutoModel.from_config(config=config)
                print("*** BERT model from scratch")

            self.pooling = pooling
            if 'avg' == pooling:
                print('*** Pooling: Average')
            elif 'max' == pooling:
                print('*** Pooling: Max')
            elif 'cls' == pooling:
                print('*** Pooling: [CLS]')
            else:
                exit()
            hidden_size = self.encoder.config.hidden_size

        if 'textcnn' == model_name:
            assert embed_dim and vocab_size, 'You should set \'embed_dim\' and \'vocab_size\' when using TextCNN as encoder'
            self.encoder = TextCNN(
                embed_dim=embed_dim,
                vocab_size=vocab_size,
            )
            print("*** TextCNN model from scratch")
            hidden_size = self.encoder.feature_dim
        
        self.loss_name = loss_name
        if loss_name == 'classification':
            print('*** Classification Loss')
            if num_labels is None:
                print('You should set \'num_labels\', when using classification loss.')
                exit()
            self.head = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(hidden_size, int(hidden_size/2)),
                nn.ReLU(),
                nn.Linear(int(hidden_size/2), num_labels),
                # nn.Sigmoid(),
            )
            self.loss = nn.CrossEntropyLoss()
        if loss_name == 'regression':
            print('*** Regression Loss')
            self.head = nn.Sequential(
                # nn.Dropout(p=0.5),
                # nn.Linear(hidden_size, int(hidden_size/2)),
                # nn.ReLU(),
                nn.Linear(hidden_size, 1),
                # nn.Sigmoid(),
            )
            self.loss = nn.MSELoss()

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        if 'bert' in self.model_name and token_type_ids is not None:
            output = self.encoder(input_ids, attention_mask, token_type_ids)
            word_embeds = output.last_hidden_state
            if 'avg' == self.pooling:
                sent_embeds = self.avg_pooling(word_embeds, attention_mask)
            if 'max' == self.pooling:
                sent_embeds = self.max_pooling(word_embeds, attention_mask)
            if 'cls' == self.pooling:
                sent_embeds = output.pooler_output
        if 'textcnn' == self.model_name:
            sent_embeds = self.encoder(input_ids)
        logits = self.head(sent_embeds)
        if labels is not None:
            if self.loss_name == 'regression':
                loss = self.loss(
                    logits.view(-1),
                    labels
                )
            if self.loss_name == 'classification':
                loss = self.loss(
                    logits,
                    labels.view(-1)
                )
            return logits, loss
        else:
            return logits

    def avg_pooling(self, input_features, attention_mask):
        '''Average pooling
        args:
            input_features: (bs, seq_len, hidden_size)
            attention_mask: (bs, seq_len)
        '''
        length = torch.sum(attention_mask, dim=-1).unsqueeze(-1)
        sent_features = torch.sum(input_features * attention_mask.unsqueeze(-1), dim=1) / length
        return sent_features

    def max_pooling(self, input_features, attention_mask):
        '''Max pooling
        args:
            input_features: (bs, seq_len, hidden_size)
            attention_mask: (bs, seq_len)
        '''
        sent_features = torch.max(input_features, dim=1)[0]
        return sent_features

        

# source code: https://github.com/laihuiyuan/pre-trained-formality-transfer/blob/main/classifier/textcnn.py
class TextCNN(nn.Module):
    '''A style classifier TextCNN'''

    def __init__(self, embed_dim, vocab_size, embedding=None,):
        super(TextCNN, self).__init__()
        filter_sizes = [1, 2, 3, 4, 5]
        num_filters = [128, 128, 128, 128, 128]
        self.feature_dim = sum(num_filters)
        self.embeder = EmbeddingLayer(vocab_size, embed_dim, embedding)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, n, (f, embed_dim))
            for (n, f) in zip(num_filters, filter_sizes)
        ])


    def forward(self, inp):
        inp = self.embeder(inp).unsqueeze(1) # (batch_size, 1, seq_len, hidden_size)
        convs = [F.relu(conv(inp)).squeeze(3) for conv in self.convs]
        pools = [F.max_pool1d(conv, conv.size(2)).squeeze(2) for conv in convs]
        out = torch.cat(pools, 1)
        return out

class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, embed_dim, embeding):
        super(EmbeddingLayer, self).__init__()
        self.embeding = nn.Embedding(vocab_size, embed_dim)
        if embeding is not None:
            self.embeding.weight.data = torch.FloatTensor(embeding)

    def forward(self, x):
        if len(x.size()) == 2:
            y = self.embeding(x)
        else:
            y = torch.matmul(x, self.embeding.weight)
        return y

# pair_wise model
class RankNet(nn.Module):
    def __init__(self,
                 score_function,
                 gamma=0.,
                 ) -> None:
        super(RankNet, self).__init__()
        self.score_function = score_function # 本质是一个文本匹配模型
        self.gamma = gamma
        print('*** Focal loss gamma: ', self.gamma)


    def forward(self, text_prompt_1_input_ids, text_prompt_2_input_ids, text_prompt_1_attention_mask, text_prompt_2_attention_mask, text_prompt_1_token_type_ids=None, text_prompt_2_token_type_ids=None):
        batch_size = text_prompt_1_input_ids.shape[0]
        device = text_prompt_1_input_ids.device
        labels = torch.ones(batch_size,).to(device)
        # labels_2 = torch.zeros(batch_size,).to(device)
        score_1 = self.score_function(
            text_prompt_1_input_ids,
            text_prompt_1_attention_mask,
            text_prompt_1_token_type_ids,
        )
        score_2 = self.score_function(
            text_prompt_2_input_ids,
            text_prompt_2_attention_mask,
            text_prompt_2_token_type_ids,
        )
        diff = score_1 - score_2
        # diff_2 = score_2 - score_1
        # print(score_1.view(-1).detach().clone().cpu().numpy())
        # print(score_2.view(-1).detach().clone().cpu().numpy())
        p = F.sigmoid(diff)
        # p_2 = F.sigmoid(diff_2)
        
        # loss_fct = nn.BCELoss()
        # loss = loss_fct(
        #     p.view(-1),
        #     labels.view(-1)
        # )
        
        ## Margin Loss
        # loss_fct = nn.MarginRankingLoss(margin=0.01)
        # loss = loss_fct(
        #     F.sigmoid(score_1.view(-1)),
        #     F.sigmoid(score_2.view(-1)),
        #     labels.view(-1)
        # )

        loss_fct = nn.BCELoss(reduction='none')
        bce_loss = loss_fct(
            p.view(-1),
            labels.view(-1)
        )
        gamma = self.gamma
        focal_loss = torch.pow((1-p), gamma).view(-1) * bce_loss
        loss = focal_loss.mean()
        # import pdb
        # pdb.set_trace()
        p_np = p.view(-1).detach().clone().cpu().numpy()
        labels_np = labels.view(-1).detach().clone().cpu().numpy()
        # import pdb
        # pdb.set_trace()
        return loss, p_np, labels_np

class PointWiseNet(nn.Module):
    def __init__(self, score_function, temperature=1., gamma=0.) -> None:
        super(PointWiseNet, self).__init__()
        self.score_function = score_function
        self.temperature = temperature
        self.gamma = gamma
        print(f'*** gamma: {gamma} | temperature: {temperature}')
    
    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None, alphas=-1, class_weights=None):
        score = self.score_function(
            input_ids,
            attention_mask,
            token_type_ids,
        )
        p = F.sigmoid(score / self.temperature)
        logits = score
        

        # loss_fct = nn.BCELoss()
        # loss = loss_fct(
        #     p.view(-1),
        #     labels.view(-1)
        # )

        # hard_labels = torch.masked_fill(labels, labels > 0, 1.)
        # weight=labels + 1.

        bce_loss = F.binary_cross_entropy_with_logits(logits.view(-1), labels.view(-1), reduction='none')
        pt = torch.exp(-bce_loss)
        gamma = self.gamma
        if isinstance(alphas, float):
            focal_loss = class_weights*torch.pow((1-pt), gamma).view(-1) * bce_loss
        elif isinstance(alphas, torch.Tensor):
            focal_loss = class_weights*alphas*torch.pow((1-pt), gamma).view(-1) * bce_loss

        loss = focal_loss.mean()

        ## focal loss
        # bce_loss = F.binary_cross_entropy_with_logits(logits.view(-1), labels.view(-1), reduction='none')
        # pt = torch.exp(-bce_loss)
        # gamma = self.gamma
        # focal_loss = torch.pow((1-pt), gamma).view(-1) * bce_loss
        # loss = focal_loss.mean()

        # loss_fct = nn.MSELoss()
        # loss = loss_fct(
        #     p.view(-1),
        #     labels.view(-1)
        # )
        
        p_np = p.view(-1).detach().clone().cpu().numpy()
        labels_np = labels.view(-1).detach().clone().cpu().numpy()
        return loss, p_np, labels_np
    
class InfoNCENet(nn.Module):
    def __init__(self, score_function, temperature=1.) -> None:
        super(InfoNCENet, self).__init__()
        self.score_function = score_function
        self.temperature = temperature
    
    def forward(self, pos_input_ids, pos_attention_mask, pos_token_type_ids, neg_input_ids, neg_attention_mask, neg_token_type_ids, neg_num_per_sample):
        '''
        '''
        batch_size = pos_input_ids.shape[0]
        pos_score = self.score_function(
            pos_input_ids,
            pos_attention_mask,
            pos_token_type_ids
        ).view(-1) # (bs, )

        neg_score = self.score_function(
            neg_input_ids,
            neg_attention_mask,
            neg_token_type_ids
        ).reshape(batch_size, neg_num_per_sample) # (bs, num_neg)

        exp_pos_score = torch.exp(pos_score/self.temperature)
        exp_neg_score = torch.exp(neg_score/self.temperature)

        infonce_loss = torch.mean(torch.log(exp_pos_score / (exp_pos_score) + torch.sum(exp_neg_score, dim=-1)))
        return infonce_loss